"""Shared helpers: paths, cache, ffmpeg wrappers, audio IO, colors, parsing."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
MODELS = Path(os.environ.get("REEL_MODELS", ROOT / "models"))  # downloaded on first use
CACHE = Path(os.environ.get("REEL_CACHE", Path.home() / ".cache" / "reel"))
SR = 48000  # internal audio sample rate

FF = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]


class ReelError(Exception):
    """User-facing error (bad project file, missing media...)."""


def log(*a):
    if not os.environ.get("REEL_QUIET"):
        print(*a, file=sys.stderr, flush=True)


def sha(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode())
        h.update(b"\0")
    return h.hexdigest()[:20]


def file_sig(path) -> list:
    st = Path(path).stat()
    return [str(Path(path).resolve()), st.st_size, int(st.st_mtime)]


def cache_dir(kind: str) -> Path:
    d = CACHE / kind
    d.mkdir(parents=True, exist_ok=True)
    return d


def run(cmd, input=None, **kw):
    cmd = [str(c) for c in cmd]
    r = subprocess.run(cmd, input=input, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)
    if r.returncode != 0:
        err = r.stderr.decode(errors="replace")[-3000:]
        raise ReelError(f"{cmd[0]} failed (exit {r.returncode}): {' '.join(cmd[:12])} ...\n{err}")
    return r


# ---------------------------------------------------------------- media probe
_probe_cache: dict = {}


def probe(path) -> dict:
    key = str(path)
    if key not in _probe_cache:
        r = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path])
        _probe_cache[key] = json.loads(r.stdout)
    return _probe_cache[key]


def media_info(path) -> dict:
    if not Path(path).exists():
        raise ReelError(f"file not found: {path}")
    p = probe(path)
    info = {"duration": float(p.get("format", {}).get("duration") or 0), "has_audio": False,
            "has_video": False, "width": 0, "height": 0, "fps": 0.0}
    for s in p.get("streams", []):
        if s.get("codec_type") == "audio":
            info["has_audio"] = True
        elif s.get("codec_type") == "video" and not info["has_video"]:
            if s.get("disposition", {}).get("attached_pic"):
                continue
            info["has_video"] = True
            info["width"], info["height"] = int(s.get("width", 0)), int(s.get("height", 0))
            rot = 0
            for sd in s.get("side_data_list", []) or []:
                if "rotation" in sd:
                    rot = int(sd["rotation"])
            if abs(rot) in (90, 270):
                info["width"], info["height"] = info["height"], info["width"]
            fr = s.get("avg_frame_rate") or s.get("r_frame_rate") or "0/1"
            try:
                n, d = fr.split("/")
                info["fps"] = float(n) / float(d) if float(d) else 0.0
            except Exception:
                pass
            if not info["duration"] and s.get("duration"):
                info["duration"] = float(s["duration"])
    return info


# ---------------------------------------------------------------- audio IO
def load_audio(path, sr=SR, ch=2, start=None, dur=None, af=None) -> np.ndarray:
    """Decode any audio/video file to float32 array of shape (n, ch)."""
    cmd = list(FF)
    if start:
        cmd += ["-ss", f"{start:.4f}"]
    cmd += ["-i", path]
    if dur:
        cmd += ["-t", f"{dur:.4f}"]
    cmd += ["-vn"]
    if af:
        cmd += ["-af", af]
    cmd += ["-f", "f32le", "-ac", str(ch), "-ar", str(sr), "-"]
    r = run(cmd)
    a = np.frombuffer(r.stdout, dtype=np.float32)
    return a.reshape(-1, ch).copy()


def save_wav(path, data: np.ndarray, sr=SR):
    """Write float array (n,) or (n,ch) as 16-bit PCM wav."""
    d = np.asarray(data, dtype=np.float32)
    if d.ndim == 1:
        d = d[:, None]
    pcm = (np.clip(d, -1, 1) * 32767).astype("<i2")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(d.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def read_wav(path):
    """Read 16-bit PCM wav -> (float32 (n,ch), sr). Falls back to ffmpeg for others."""
    try:
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() == 2:
                n, ch, sr = w.getnframes(), w.getnchannels(), w.getframerate()
                a = np.frombuffer(w.readframes(n), dtype="<i2").astype(np.float32) / 32768
                return a.reshape(-1, ch), sr
    except wave.Error:
        pass
    return load_audio(path), SR


# ---------------------------------------------------------------- parsing
def parse_time(v, what="time") -> float:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().rstrip("s")
    try:
        if ":" in s:
            parts = [float(x) for x in s.split(":")]
            t = 0.0
            for p in parts:
                t = t * 60 + p
            return t
        return float(s)
    except ValueError:
        raise ReelError(f"bad {what}: {v!r} (use seconds like 2.5 or m:ss like 1:05.5)")


def parse_ranges(spec: str):
    """'0:03-0:10,12-15.5' -> [(3,10),(12,15.5)]"""
    out = []
    for part in re.split(r"[,\s]+", spec.strip()):
        if not part:
            continue
        m = re.match(r"^([^-]+)-([^-]*)$", part)
        if not m:
            raise ReelError(f"bad range {part!r}; use start-end like 3-10 or 0:03-0:10")
        a = parse_time(m.group(1))
        b = parse_time(m.group(2)) if m.group(2) else None
        out.append((a, b))
    return out


def px(v, total: float, default=None) -> float:
    """Number = pixels; '50%' = percent of total; None -> default."""
    if v is None:
        return default
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s.endswith("%"):
        return float(s[:-1]) / 100.0 * total
    named = {"left": 0.0, "top": 0.0, "center": 0.5, "middle": 0.5, "right": 1.0, "bottom": 1.0}
    if s in named:
        return named[s] * total
    try:
        return float(s.rstrip("px"))
    except ValueError:
        raise ReelError(f"bad position/size {v!r}; use pixels (540) or percent ('50%')")


NAMED_COLORS = {
    "white": "#ffffff", "black": "#000000", "red": "#ff3b30", "green": "#34c759", "blue": "#0a84ff",
    "yellow": "#ffe600", "orange": "#ff9500", "purple": "#af52de", "pink": "#ff2d92", "cyan": "#32d7ff",
    "teal": "#30b0c7", "gray": "#8e8e93", "grey": "#8e8e93", "brown": "#a2845e", "gold": "#ffc300",
    "lime": "#a4ff3b", "navy": "#0b1f4b", "magenta": "#ff00ff", "transparent": "#00000000",
    "darkgray": "#2c2c2e", "lightgray": "#d1d1d6", "mint": "#00c7be", "indigo": "#5856d6",
}


def rgba(c, default=(255, 255, 255, 255)):
    """Parse color -> (r,g,b,a) ints. Accepts #rgb #rgba #rrggbb #rrggbbaa, names, [r,g,b(,a)]."""
    if c is None:
        return default
    if isinstance(c, (list, tuple)):
        v = [int(x if x > 1 or isinstance(x, int) else x * 255) for x in c]
        if len(v) == 3:
            v.append(255)
        return tuple(v[:4])
    s = str(c).strip().lower()
    s = NAMED_COLORS.get(s, s)
    if s.startswith("#"):
        h = s[1:]
        if len(h) in (3, 4):
            h = "".join(ch * 2 for ch in h)
        if len(h) == 6:
            h += "ff"
        if len(h) == 8:
            try:
                return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4, 6))
            except ValueError:
                pass
    m = re.match(r"rgba?\(([^)]*)\)", s)
    if m:
        v = [float(x) for x in m.group(1).split(",")]
        a = v[3] if len(v) > 3 else 1.0
        return (int(v[0]), int(v[1]), int(v[2]), int(a * 255 if a <= 1 else a))
    raise ReelError(f"bad color {c!r}; use '#ff0000', '#ff000080', a name like 'yellow', or [255,0,0]")


def mix_color(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(4))


def resolve_path(p, base: Path) -> Path:
    """Project paths: relative to the project file, `~` expanded, and `reel:x/y` = Reel's bundled assets/x/y
    (e.g. "reel:brand/reel-icon.svg") so projects don't depend on where Reel is installed."""
    if p is None:
        return None
    if str(p).startswith("reel:"):
        return ASSETS / str(p)[5:].lstrip("/")
    q = Path(os.path.expanduser(str(p)))
    if not q.is_absolute():
        q = base / q
    return q


def measure_lufs(path) -> float:
    """Integrated loudness (EBU R128) via ffmpeg's ebur128 filter."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-i", str(path), "-af", "ebur128=framelog=quiet",
                        "-f", "null", "-"], capture_output=True, text=True)
    m = re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", r.stderr)
    try:
        return float(m[-1]) if m else -70.0
    except ValueError:
        return -70.0


def soft_limit(x, ceiling=0.95, knee=0.75):
    """Transparent below `knee`, tanh-compressed above, never exceeds `ceiling`."""
    a = np.abs(x)
    over = a > knee
    if np.any(over):
        span = ceiling - knee
        y = x.copy()
        y[over] = np.sign(x[over]) * (knee + span * np.tanh((a[over] - knee) / span))
        return y
    return x
