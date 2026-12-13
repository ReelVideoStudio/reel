"""Audio mixdown in numpy: voices, sfx, clip audio, music with sidechain ducking; loudness to -14 LUFS."""
from __future__ import annotations

import json
import re

import numpy as np

from .util import FF, SR, load_audio, read_wav, run, save_wav

_decoded: dict = {}


def _load(path, start=None, dur=None, speed=1.0):
    key = (path, start, dur, speed)
    a = _decoded.get(key)
    if a is None:
        af = None
        if speed and abs(speed - 1.0) > 1e-3:
            parts, s = [], speed
            while s > 2.0:
                parts.append("atempo=2.0")
                s /= 2.0
            while s < 0.5:
                parts.append("atempo=0.5")
                s /= 0.5
            parts.append(f"atempo={s:.5f}")
            af = ",".join(parts)
        a = load_audio(path, SR, 2, start, dur, af)
        _decoded[key] = a
    return a


def _fade(x, fin, fout):
    n = len(x)
    if fin:
        k = min(n, int(fin * SR))
        x[:k] *= np.linspace(0, 1, k)[:, None]
    if fout:
        k = min(n, int(fout * SR))
        x[n - k:] *= np.linspace(1, 0, k)[:, None]
    return x


def duck_gain(voice_bus, depth=0.35, attack=0.04, release=0.35):
    """voice_bus: mono abs signal -> per-sample gain for music."""
    blk = SR // 100
    nb = len(voice_bus) // blk + 1
    pad = np.zeros(nb * blk)
    pad[: len(voice_bus)] = voice_bus
    rms = np.sqrt(np.mean(pad.reshape(nb, blk) ** 2, axis=1))
    active = (rms > 0.02).astype(np.float64)
    out = np.zeros(nb)
    v = 0.0
    ka = 1 - np.exp(-0.01 / attack)
    kr = 1 - np.exp(-0.01 / release)
    for i in range(nb):
        x = active[i]
        v += (x - v) * (ka if x > v else kr)
        out[i] = v
    g = 1 - (1 - depth) * out
    return np.interp(np.arange(len(voice_bus)) / blk, np.arange(nb), g)


def mix(plan, out_wav, t0=0.0, t1=None):
    t1 = plan.total if t1 is None else t1
    n = max(1, int(round((t1 - t0) * SR)))
    bus = np.zeros((n, 2), np.float64)
    vbus = np.zeros(n, np.float64)
    for a in plan.audio:
        x = _load(a["path"], a.get("start"), a.get("dur"), a.get("speed", 1.0)).astype(np.float64) * a["volume"]
        x = _fade(x.copy(), a.get("fade_in"), a.get("fade_out"))
        o = int(round((a["at"] - t0) * SR))
        if o < 0:
            x = x[-o:]
            o = 0
        if o >= n or len(x) == 0:
            continue
        x = x[: n - o]
        bus[o:o + len(x)] += x
        if a["kind"] == "voice" or (a["kind"] == "video" and a["volume"] >= 0.5):
            vbus[o:o + len(x)] += np.abs(x[:, 0])
    m = plan.music
    if m:
        x = _load(m["path"], m.get("start") or None).astype(np.float64)
        total_n = int(round(plan.total * SR))
        if len(x) < total_n and m.get("loop"):
            x = np.tile(x, (total_n // max(1, len(x)) + 1, 1))
        x = x[:total_n]
        if len(x) < total_n:
            x = np.vstack([x, np.zeros((total_n - len(x), 2))])
        x = _fade(x.copy(), m.get("fade_in"), m.get("fade_out", 0.6))
        x = x[int(round(t0 * SR)): int(round(t0 * SR)) + n]
        if len(x) < n:
            x = np.vstack([x, np.zeros((n - len(x), 2))])
        g = duck_gain(vbus) if m.get("duck") else 1.0
        bus += x * m["volume"] * (g[:, None] if not np.isscalar(g) else g)
    peak = np.max(np.abs(bus)) if len(bus) else 0
    if peak > 0.99:
        bus *= 0.99 / peak
    save_wav(out_wav, bus.astype(np.float32), SR)
    return out_wav


def loudnorm_filter(wav, target=-14.0, tp=-1.5, lra=11):
    """Two-pass loudnorm: measure now, return the linear second-pass filter string (or None if silent)."""
    r = run(["ffmpeg", "-hide_banner", "-nostdin", "-i", wav, "-af",
             f"loudnorm=I={target}:TP={tp}:LRA={lra}:print_format=json", "-f", "null", "-"])
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", r.stderr.decode(errors="replace"), re.S)
    if not m:
        return None
    d = json.loads(m.group(0))
    try:
        if float(d["input_i"]) < -60:
            return None
    except ValueError:
        return None
    return (f"loudnorm=I={target}:TP={tp}:LRA={lra}:measured_I={d['input_i']}:measured_TP={d['input_tp']}:"
            f"measured_LRA={d['input_lra']}:measured_thresh={d['input_thresh']}:offset={d['target_offset']}:linear=true")
