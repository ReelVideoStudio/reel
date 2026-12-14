"""Easing, keyframes and the in/out/loop animation presets."""
from __future__ import annotations

import math

from .util import ReelError, mix_color, rgba


def _out_bounce(x):
    n, d = 7.5625, 2.75
    if x < 1 / d:
        return n * x * x
    if x < 2 / d:
        x -= 1.5 / d
        return n * x * x + 0.75
    if x < 2.5 / d:
        x -= 2.25 / d
        return n * x * x + 0.9375
    x -= 2.625 / d
    return n * x * x + 0.984375


C1 = 1.70158
C3 = C1 + 1
EASES = {
    "linear": lambda x: x,
    "in": lambda x: x * x, "out": lambda x: 1 - (1 - x) ** 2, "inOut": lambda x: 2 * x * x if x < .5 else 1 - (-2 * x + 2) ** 2 / 2,
    "inQuad": lambda x: x * x, "outQuad": lambda x: 1 - (1 - x) ** 2,
    "inOutQuad": lambda x: 2 * x * x if x < .5 else 1 - (-2 * x + 2) ** 2 / 2,
    "inCubic": lambda x: x ** 3, "outCubic": lambda x: 1 - (1 - x) ** 3,
    "inOutCubic": lambda x: 4 * x ** 3 if x < .5 else 1 - (-2 * x + 2) ** 3 / 2,
    "inSine": lambda x: 1 - math.cos(x * math.pi / 2), "outSine": lambda x: math.sin(x * math.pi / 2),
    "inOutSine": lambda x: -(math.cos(math.pi * x) - 1) / 2,
    "inExpo": lambda x: 0 if x == 0 else 2 ** (10 * x - 10), "outExpo": lambda x: 1 if x == 1 else 1 - 2 ** (-10 * x),
    "inBack": lambda x: C3 * x ** 3 - C1 * x * x, "outBack": lambda x: 1 + C3 * (x - 1) ** 3 + C1 * (x - 1) ** 2,
    "inOutBack": lambda x: ((2 * x) ** 2 * ((C1 * 1.525 + 1) * 2 * x - C1 * 1.525)) / 2 if x < .5 else
    ((2 * x - 2) ** 2 * ((C1 * 1.525 + 1) * (x * 2 - 2) + C1 * 1.525) + 2) / 2,
    "outElastic": lambda x: x if x in (0, 1) else 2 ** (-10 * x) * math.sin((x * 10 - .75) * (2 * math.pi) / 3) + 1,
    "outBounce": _out_bounce, "inBounce": lambda x: 1 - _out_bounce(1 - x),
    "step": lambda x: 0.0 if x < 1 else 1.0,
}


def ease(name, x):
    x = 0.0 if x < 0 else 1.0 if x > 1 else x
    f = EASES.get(name or "inOutCubic")
    if f is None:
        raise ReelError(f"unknown easing {name!r}. Options: {', '.join(EASES)}")
    return f(x)


def _lerp(a, b, t):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a + (b - a) * t
    if isinstance(a, str) or isinstance(b, str):
        try:
            return mix_color(rgba(a), rgba(b), t)
        except ReelError:
            return a if t < 1 else b
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return [_lerp(x, y, t) for x, y in zip(a, b)]
    return a if t < 1 else b


def keyframes(kf, t, default=None):
    """kf: [[time, value, ease?], ...] (time relative to layer start). Holds ends."""
    if not isinstance(kf, list) or not kf or not isinstance(kf[0], (list, tuple)):
        return kf if kf is not None else default
    if t <= kf[0][0]:
        return kf[0][1]
    for i in range(1, len(kf)):
        t0, v0 = kf[i - 1][0], kf[i - 1][1]
        t1, v1 = kf[i][0], kf[i][1]
        if t <= t1:
            e = kf[i][2] if len(kf[i]) > 2 else "inOutCubic"
            u = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
            return _lerp(v0, v1, ease(e, u))
    return kf[-1][1]


class State:
    __slots__ = ("dx", "dy", "sx", "sy", "rot", "alpha", "reveal", "blur", "words", "rx", "ry")

    def __init__(self):
        self.dx = self.dy = self.rot = self.blur = 0.0
        self.rx = self.ry = 0.0  # 3D tilt (deg): perspective for 2D layers, model rotation for 3D layers
        self.sx = self.sy = self.alpha = self.reveal = 1.0
        self.words = None  # (mode, progress) for text reveals


# ---------------------------------------------------------------- presets
def _in_effect(name, p, s: State, W, H, amt):
    """Apply entrance effect at progress p (0 -> hidden, 1 -> settled)."""
    if name == "none":
        return
    oc = ease("outCubic", p)
    if name == "fade":
        s.alpha *= p
    elif name == "pop":
        k = ease("outBack", p)
        s.sx *= k
        s.sy *= k
        s.alpha *= min(1, p * 4)
    elif name == "zoom":
        k = 0.35 + 0.65 * oc
        s.sx *= k
        s.sy *= k
        s.alpha *= p
    elif name == "grow":
        s.sx *= oc
        s.sy *= oc
    elif name == "elastic":
        k = ease("outElastic", p)
        s.sx *= k
        s.sy *= k
    elif name in ("slide-up", "slide-down", "slide-left", "slide-right"):
        d = (1 - oc) * (amt or 260)
        s.alpha *= min(1, p * 2)
        if name == "slide-up":
            s.dy += d
        elif name == "slide-down":
            s.dy -= d
        elif name == "slide-left":
            s.dx += d
        else:
            s.dx -= d
    elif name in ("fly-up", "fly-down", "fly-left", "fly-right"):
        k = 1 - ease("outBack", p) if amt is None else 1 - oc
        if name == "fly-up":
            s.dy += k * (amt or H)
        elif name == "fly-down":
            s.dy -= k * (amt or H)
        elif name == "fly-left":
            s.dx += k * (amt or W)
        else:
            s.dx -= k * (amt or W)
    elif name == "drop":
        s.dy -= (1 - ease("outBounce", p)) * (amt or 900)
    elif name == "rise":
        s.dy += (1 - ease("outBack", p)) * (amt or 400)
        s.alpha *= min(1, p * 3)
    elif name == "spin":
        s.rot -= (1 - oc) * (amt or 360)
        k = ease("outBack", p)
        s.sx *= k
        s.sy *= k
    elif name == "flip":
        s.sx *= ease("outBack", p)
    elif name == "stretch":
        s.sx *= 1 + (1 - ease("outElastic", p)) * 0.6
        s.sy *= ease("outElastic", p)
    elif name == "blur":
        s.blur += (1 - oc) * (amt or 40)
        s.alpha *= p
    elif name == "flip-y":  # 3D card flip around the vertical axis
        s.ry += (1 - ease("outBack", p)) * (amt or 90)
        s.alpha *= min(1, p * 4)
    elif name == "flip-x":  # 3D flip around the horizontal axis (falls forward into place)
        s.rx -= (1 - ease("outBack", p)) * (amt or 90)
        s.alpha *= min(1, p * 4)
    elif name == "tumble":  # spins in on two axes while growing
        k = 1 - oc
        s.ry -= k * (amt or 270)
        s.rx += k * 50
        g = 0.3 + 0.7 * ease("outBack", p)
        s.sx *= g
        s.sy *= g
        s.alpha *= min(1, p * 3)
    elif name == "hinge":  # swings down into place like a sign (hinged at the anchor; use anchor: top)
        s.rx += (1 - ease("outElastic", p)) * (amt or 80)
        s.alpha *= min(1, p * 4)
    elif name in ("type", "draw", "wipe"):
        s.reveal *= p
    elif name in ("words", "speech"):
        s.words = (name, p)
    else:
        raise ReelError(f"unknown animation {name!r}. Options: {', '.join(IN_PRESETS)}")


IN_PRESETS = ["fade", "pop", "zoom", "grow", "elastic", "slide-up", "slide-down", "slide-left", "slide-right",
              "fly-up", "fly-down", "fly-left", "fly-right", "drop", "rise", "spin", "flip", "stretch", "blur",
              "flip-x", "flip-y", "tumble", "hinge", "type", "draw", "wipe", "words", "speech", "none"]
OUT_OPPOSITE = {"slide-up": "slide-down", "slide-down": "slide-up", "slide-left": "slide-right",
                "slide-right": "slide-left", "fly-up": "fly-down", "fly-down": "fly-up",
                "fly-left": "fly-right", "fly-right": "fly-left", "rise": "drop"}
DEFAULT_IN_DUR = {"type": None, "words": None, "speech": None, "draw": 0.8, "drop": 0.8, "fly-up": 0.6,
                  "fly-down": 0.6, "fly-left": 0.6, "fly-right": 0.6, "elastic": 0.8, "stretch": 0.7, "wipe": 0.6,
                  "flip-x": 0.7, "flip-y": 0.7, "tumble": 0.9, "hinge": 1.1}


def _out_effect(name, p, s: State, W, H, amt):
    """Exit effect at progress p (0 -> still visible, 1 -> gone)."""
    if name == "drop":  # fall off the bottom
        s.dy += ease("inBack", p) * (amt or H)
        return
    if name in ("words", "speech", "type"):
        s.alpha *= 1 - p
        return
    _in_effect(OUT_OPPOSITE.get(name, name), 1 - p, s, W, H, amt)


LOOPS = ["float", "bob", "wiggle", "sway", "pulse", "breathe", "spin", "shake", "jelly", "blink", "orbit",
         "heartbeat", "swing", "hover", "turn", "rock", "tilt", "wobble"]


def _loop(name, lt, s: State, amp, speed):
    sp = speed or 1.0
    if name == "float":
        s.dy += math.sin(lt * 2 * math.pi * 0.5 * sp) * (amp or 18)
    elif name == "hover":
        s.dy += math.sin(lt * 2 * math.pi * 0.35 * sp) * (amp or 10)
        s.rot += math.sin(lt * 2 * math.pi * 0.27 * sp) * 2
    elif name == "bob":
        s.dy -= abs(math.sin(lt * math.pi * 1.6 * sp)) * (amp or 22)
    elif name == "wiggle":
        s.rot += math.sin(lt * 2 * math.pi * 1.6 * sp) * (amp or 7)
    elif name == "sway":
        s.rot += math.sin(lt * 2 * math.pi * 0.4 * sp) * (amp or 4)
    elif name == "swing":
        s.rot += math.sin(lt * 2 * math.pi * 0.8 * sp) * (amp or 15)
    elif name == "pulse":
        k = 1 + math.sin(lt * 2 * math.pi * 1.0 * sp) * (amp or 0.05)
        s.sx *= k
        s.sy *= k
    elif name == "heartbeat":
        ph = (lt * sp) % 1.0
        k = 1 + (amp or 0.08) * (math.exp(-((ph - 0.1) / 0.05) ** 2) + 0.6 * math.exp(-((ph - 0.3) / 0.05) ** 2))
        s.sx *= k
        s.sy *= k
    elif name == "breathe":
        k = math.sin(lt * 2 * math.pi * 0.3 * sp) * (amp or 0.03)
        s.sy *= 1 + k
        s.sx *= 1 - k * 0.5
    elif name == "jelly":
        k = math.sin(lt * 2 * math.pi * 2.0 * sp) * (amp or 0.06)
        s.sx *= 1 + k
        s.sy *= 1 - k
    elif name == "spin":
        s.rot += lt * 360 * 0.5 * sp * (1 if (amp or 1) > 0 else -1)
    elif name == "shake":
        a = amp or 9
        s.dx += a * (math.sin(lt * 71.3 * sp) + math.sin(lt * 43.1 * sp)) / 2
        s.dy += a * (math.sin(lt * 57.7 * sp) + math.sin(lt * 37.9 * sp)) / 2
    elif name == "blink":
        s.alpha *= 1.0 if math.sin(lt * 2 * math.pi * 1.5 * sp) > -0.3 else 0.0
    elif name == "orbit":
        a = amp or 40
        s.dx += math.cos(lt * 2 * math.pi * 0.4 * sp) * a
        s.dy += math.sin(lt * 2 * math.pi * 0.4 * sp) * a
    elif name == "turn":  # continuous 3D turn around the vertical axis (turntable), 1 turn / 4 s
        s.ry += lt * 90 * sp * (1 if (amp or 1) > 0 else -1)
    elif name == "rock":  # 3D rock left/right
        s.ry += math.sin(lt * 2 * math.pi * 0.35 * sp) * (amp or 22)
    elif name == "tilt":  # 3D nod forward/back
        s.rx += math.sin(lt * 2 * math.pi * 0.3 * sp) * (amp or 14)
    elif name == "wobble":  # 3D figure-eight wobble
        a = amp or 16
        s.ry += math.sin(lt * 2 * math.pi * 0.4 * sp) * a
        s.rx += math.sin(lt * 2 * math.pi * 0.8 * sp) * a * 0.5
    else:
        raise ReelError(f"unknown loop {name!r}. Options: {', '.join(LOOPS)}")


def norm_effect(spec, default_dur=0.4):
    """'pop' | {'type':'pop','dur':0.5,'ease':..,'amount':..,'delay':..} -> dict"""
    if spec is None or spec is False:
        return None
    if isinstance(spec, str):
        spec = {"type": spec}
    d = dict(spec)
    d.setdefault("dur", DEFAULT_IN_DUR.get(d["type"], default_dur))
    return d


def norm_loops(spec):
    if not spec:
        return []
    if isinstance(spec, (str, dict)):
        spec = [spec]
    out = []
    for it in spec:
        if isinstance(it, str):
            it = {"type": it}
        if it["type"] not in LOOPS:
            raise ReelError(f"unknown loop {it['type']!r}. Options: {', '.join(LOOPS)}")
        out.append(it)
    return out


def evaluate(layer, lt: float, ldur: float, W, H) -> State:
    """Combine in/out/loop presets for local time lt within a layer that lasts ldur seconds."""
    s = State()
    fin = layer.get("_in")
    if fin and fin["type"] != "none":  # "none" = fully visible from its first frame
        dur = fin["dur"] if fin["dur"] is not None else layer.get("_auto_in_dur", 0.8)
        p = (lt - fin.get("delay", 0)) / dur if dur > 0 else 1.0
        if p < 1:
            _in_effect(fin["type"], max(0.0, p), s, W, H, fin.get("amount"))
            if p <= 0 and fin["type"] not in ("words", "speech", "type", "draw", "wipe"):
                s.alpha = 0.0
        elif fin["type"] in ("words", "speech"):
            s.words = (fin["type"], 1.0)
    fout = layer.get("_out")
    if fout:
        dur = fout["dur"] or 0.3
        p = (lt - (ldur - dur)) / dur if dur > 0 else 0
        if p > 0:
            _out_effect(fout["type"], min(1.0, p), s, W, H, fout.get("amount"))
    for lp in layer.get("_loops", ()):
        _loop(lp["type"], lt + lp.get("phase", 0), s, lp.get("amp"), lp.get("speed"))
    return s
