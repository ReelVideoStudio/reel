"""Skia drawing for every layer type, backgrounds, captions and video frame readers."""
from __future__ import annotations

import math
import subprocess

import numpy as np
import skia

from . import anim
from .align import norm
from .text import Layout, get_face, word as shaped_word
from .util import FF, ReelError, mix_color, parse_time, px, rgba

ANIMATABLE = {"x", "y", "scale", "sx", "sy", "rot", "opacity", "w", "h", "r", "color", "fill", "stroke",
              "size", "blur", "mood", "look", "stroke_width", "radius", "angle", "rx", "ry", "rz", "fov", "metal",
              "rough", "depth"}


def sk(c, alpha=1.0):
    r, g, b, a = rgba(c)
    return skia.Color(r, g, b, max(0, min(255, int(a * alpha))))


def fill_paint(c, alpha=1.0):
    return skia.Paint(AntiAlias=True, Color=sk(c, alpha))


def stroke_paint(c, width, alpha=1.0, cap=skia.Paint.kRound_Cap):
    return skia.Paint(AntiAlias=True, Color=sk(c, alpha), Style=skia.Paint.kStroke_Style, StrokeWidth=width,
                      StrokeJoin=skia.Paint.kRound_Join, StrokeCap=cap)


def darker(c, k=0.6):
    r, g, b, a = rgba(c)
    return (int(r * k), int(g * k), int(b * k), a)


def lighter(c, k=0.35):
    r, g, b, a = rgba(c)
    return (int(r + (255 - r) * k), int(g + (255 - g) * k), int(b + (255 - b) * k), a)


def gradient_shader(spec, rect: skia.Rect, t=0.0):
    """spec: {'gradient': [c1,c2..], 'angle': deg, 'spin': deg/s} or {'radial': [..], 'center': [x,y]}"""
    if "radial" in spec:
        cols = [sk(c) for c in spec["radial"]]
        cx = rect.left() + px(spec.get("center", ["50%", "50%"])[0], rect.width())
        cy = rect.top() + px(spec.get("center", ["50%", "50%"])[1], rect.height())
        r = px(spec.get("radius", "75%"), max(rect.width(), rect.height()))
        return skia.GradientShader.MakeRadial(skia.Point(cx, cy), r, cols)
    cols = [sk(c) for c in spec["gradient"]]
    ang = math.radians(float(spec.get("angle", 180)) + float(spec.get("spin", 0)) * t)
    cx, cy = rect.centerX(), rect.centerY()
    hw = abs(math.sin(ang)) * rect.width() / 2 + abs(math.cos(ang)) * rect.height() / 2
    dx, dy = math.sin(ang) * hw, -math.cos(ang) * hw
    return skia.GradientShader.MakeLinear([skia.Point(cx - dx, cy - dy), skia.Point(cx + dx, cy + dy)], cols)


def paint_for(fill, rect, t=0.0, alpha=1.0):
    if isinstance(fill, dict):
        p = skia.Paint(AntiAlias=True, Shader=gradient_shader(fill, rect, t))
        p.setAlphaf(alpha)
        return p
    return fill_paint(fill, alpha)


# ---------------------------------------------------------------- video frames
class VideoReader:
    """Sequential RGBA frame reader with seeking; frames are pre-scaled by ffmpeg to (w,h)."""

    def __init__(self, src, w, h, fps, fit="cover", vin=0.0, vout=None, speed=1.0, loop=False):
        self.src, self.w, self.h, self.fps = src, max(2, int(w)), max(2, int(h)), fps
        self.fit, self.vin, self.vout, self.speed, self.loop = fit, vin, vout, speed, loop
        self.proc = None
        self.next = 0
        self.last = None
        self.nframes = int(((vout - vin) / speed) * fps) if vout else None
        self.size = self.w * self.h * 4

    def _vf(self):
        w, h = self.w, self.h
        sp = f"setpts=PTS/{self.speed}," if self.speed != 1.0 else ""
        if self.fit == "contain":
            core = (f"scale={w}:{h}:force_original_aspect_ratio=decrease,format=rgba,"
                    f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x00000000")
        elif self.fit == "blur":
            core = (f"split[a][b];[a]scale={w // 4}:{h // 4}:force_original_aspect_ratio=increase,crop={w // 4}:{h // 4},"
                    f"boxblur=8:2,scale={w}:{h},eq=brightness=-0.08[bg];[b]scale={w}:{h}:force_original_aspect_ratio=decrease[fg];"
                    f"[bg][fg]overlay=(W-w)/2:(H-h)/2")
        elif self.fit == "stretch":
            core = f"scale={w}:{h}"
        else:
            core = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h}"
        return f"{sp}{core},fps={self.fps},format=rgba"

    def _start(self, idx):
        self.close()
        t = self.vin + idx / self.fps * self.speed
        cmd = FF + ["-ss", f"{t:.4f}", "-i", self.src, "-an", "-sn", "-filter_complex", self._vf(),
                    "-f", "rawvideo", "-pix_fmt", "rgba", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=self.size * 2)
        self.next = idx

    def _read(self):
        buf = self.proc.stdout.read(self.size)
        if not buf or len(buf) < self.size:
            return None
        return np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 4)

    def frame(self, idx):
        if self.nframes:
            if self.loop:
                idx %= max(1, self.nframes)
            else:
                idx = min(idx, self.nframes - 1)
        idx = max(0, idx)
        if self.proc is None or idx < self.next or idx > self.next + self.fps * 2:
            self._start(idx)
        while self.next <= idx:
            f = self._read()
            if f is None:
                if self.loop and self.next > 0 and self.nframes is None:
                    self.nframes = self.next
                    return self.frame(idx)
                break
            self.last = f
            self.next += 1
        return self.last

    def image(self, idx):
        f = self.frame(idx)
        if f is None:
            return None
        return skia.Image.fromarray(f, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kUnpremul_AlphaType)

    def close(self):
        if self.proc:
            try:
                self.proc.stdout.close()
                self.proc.kill()
                self.proc.wait(timeout=2)
            except Exception:
                pass
            self.proc = None


# ---------------------------------------------------------------- images (decoding lives in images.py)
def load_image(path, blur=0.0, crop=None, outline=None):
    from .images import load_static
    return load_static(path, blur, crop, outline)


SAMPLING = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
CUBIC = skia.SamplingOptions(skia.CubicResampler.Mitchell())


def draw_image_fit(c, im, rect: skia.Rect, fit="cover", alpha=1.0, sampling=SAMPLING):
    iw, ih = im.width(), im.height()
    rw, rh = rect.width(), rect.height()
    if fit == "stretch":
        src = skia.Rect.MakeWH(iw, ih)
        dst = rect
    elif fit == "contain":
        k = min(rw / iw, rh / ih)
        dw, dh = iw * k, ih * k
        dst = skia.Rect.MakeXYWH(rect.centerX() - dw / 2, rect.centerY() - dh / 2, dw, dh)
        src = skia.Rect.MakeWH(iw, ih)
    else:  # cover
        k = max(rw / iw, rh / ih)
        sw, sh = rw / k, rh / k
        src = skia.Rect.MakeXYWH((iw - sw) / 2, (ih - sh) / 2, sw, sh)
        dst = rect
    p = skia.Paint(AntiAlias=True)
    p.setAlphaf(alpha)
    c.drawImageRect(im, src, dst, sampling, p)


# ---------------------------------------------------------------- backgrounds
def draw_bg(c, spec, lt, dur, R):
    W, H = R.W, R.H
    full = skia.Rect.MakeWH(W, H)
    if spec is None:
        c.clear(skia.ColorBLACK)
        return
    if isinstance(spec, (str, list, tuple)):
        c.drawRect(full, fill_paint(spec))
        return
    spec = dict(spec)
    if "gradient" in spec or "radial" in spec:
        if spec.get("spin"):
            c.drawRect(full, skia.Paint(Shader=gradient_shader(spec, full, lt)))
        else:
            c.drawImageRect(_cached_full(R, ("grad", repr(sorted(spec.items()))),
                                         lambda cc: cc.drawRect(full, skia.Paint(Shader=gradient_shader(spec, full, 0)))),
                            full, NEAREST)
    elif "image" in spec:
        c.clear(skia.ColorBLACK)
        from .images import frame_count, load_anim
        path = R.path(spec["image"])
        fit = spec.get("fit", "cover")
        animated = frame_count(path) > 1
        if animated:
            im = load_anim(path).image(lt * float(spec.get("speed", 1.0)))
        else:
            im = load_image(path, float(spec.get("blur", 0) or 0), spec.get("crop"))
        if fit == "blur":  # blurred cover fill behind the whole picture (landscape photos in 9:16)
            if animated:  # per frame: blur a tiny copy, then upscale (cheap)
                sw, sh = max(8, W // 12), max(8, H // 12)
                small = R.__dict__.get("_blur_small")
                if small is None or small.width() != sw:
                    small = R._blur_small = skia.Surface(sw, sh)
                sc = small.getCanvas()
                sc.clear(skia.ColorBLACK)
                # blur at the small size (filters act in canvas units, so do it before upscaling)
                sc.saveLayer(None, skia.Paint(ImageFilter=skia.ImageFilters.Blur(3.5, 3.5, skia.TileMode.kClamp)))
                draw_image_fit(sc, im, skia.Rect.MakeWH(sw, sh), "cover")
                sc.restore()
                c.drawImageRect(small.makeImageSnapshot(), full, skia.SamplingOptions(skia.FilterMode.kLinear))
            else:
                draw_image_fit(c, load_image(path, 40.0, spec.get("crop")), full, "cover")
            c.drawRect(full, fill_paint((0, 0, 0, 70)))
            fit = "contain"
        z = spec.get("zoom", [1.0, 1.12])
        if not isinstance(z, (list, tuple)):
            z = [z, z]
        k = z[0] + (z[1] - z[0]) * anim.ease("inOutSine", lt / max(dur, 0.01))
        pan = spec.get("pan", [0, 0])
        c.save()
        c.translate(W / 2 + pan[0] * lt / max(dur, .01), H / 2 + pan[1] * lt / max(dur, .01))
        c.scale(k, k)
        c.translate(-W / 2, -H / 2)
        draw_image_fit(c, im, full, fit)
        c.restore()
    elif "pattern" in spec:
        _pattern(c, spec, lt, R)
    else:
        c.drawRect(full, fill_paint(spec.get("color", "#101014")))
    if spec.get("dim"):
        c.drawRect(full, fill_paint((0, 0, 0, int(255 * float(spec["dim"])))))
    if spec.get("vignette"):
        v = float(spec["vignette"]) if not isinstance(spec["vignette"], bool) else 0.55
        sh = skia.GradientShader.MakeRadial(skia.Point(W / 2, H / 2), max(W, H) * 0.75,
                                            [skia.Color(0, 0, 0, 0), skia.Color(0, 0, 0, int(255 * v))], [0.55, 1.0])
        c.drawImageRect(_cached_full(R, ("vig", v), lambda cc: cc.drawRect(full, skia.Paint(Shader=sh)), clear=True),
                        full, NEAREST)


NEAREST = skia.SamplingOptions(skia.FilterMode.kNearest)


def _cached_full(R, key, draw_fn, clear=False):
    """Render a static full-frame layer once at output resolution and reuse the image."""
    cache = R.__dict__.setdefault("_bgcache", {})
    im = cache.get(key)
    if im is None:
        surf = skia.Surface(R.pw, R.ph)
        cc = surf.getCanvas()
        cc.clear(skia.Color(0, 0, 0, 0))
        cc.scale(R.pw / R.W, R.ph / R.H)
        draw_fn(cc)
        im = surf.makeImageSnapshot()
        if len(cache) > 24:
            cache.clear()
        cache[key] = im
    return im


def _pattern(c, spec, lt, R):
    W, H = R.W, R.H
    cols = spec.get("colors", ["#1d1d2b", "#262640"])
    a, b = cols[0], cols[1] if len(cols) > 1 else lighter(cols[0], 0.1)
    sp = float(spec.get("speed", 1.0))
    kind = spec["pattern"]
    c.drawRect(skia.Rect.MakeWH(W, H), fill_paint(a))
    pb = fill_paint(b)
    if kind == "rays":
        n = int(spec.get("count", 16))
        cx, cy = px(spec.get("cx", "50%"), W), px(spec.get("cy", "45%"), H)
        rr = math.hypot(W, H)
        path = skia.Path()
        rot = lt * 12 * sp
        for i in range(n):
            a0 = math.radians(rot + i * 360 / n)
            a1 = math.radians(rot + (i + 0.5) * 360 / n)
            path.moveTo(cx, cy)
            path.lineTo(cx + rr * math.cos(a0), cy + rr * math.sin(a0))
            path.lineTo(cx + rr * math.cos(a1), cy + rr * math.sin(a1))
            path.close()
        c.drawPath(path, pb)
    elif kind == "stripes":
        w = float(spec.get("size", 90))
        off = (lt * 60 * sp) % (2 * w)
        c.save()
        c.translate(W / 2, H / 2)
        c.rotate(float(spec.get("angle", -30)))
        L = math.hypot(W, H)
        x = -L - off
        while x < L:
            c.drawRect(skia.Rect.MakeXYWH(x, -L, w, 2 * L), pb)
            x += 2 * w
        c.restore()
    elif kind == "dots":
        s = float(spec.get("size", 70))
        r = s * 0.16
        off = (lt * 30 * sp) % s
        y = -s + off
        row = 0
        while y < H + s:
            x = -s + off + (s / 2 if row % 2 else 0)
            while x < W + s:
                c.drawCircle(x, y, r, pb)
                x += s
            y += s
            row += 1
    elif kind == "grid":
        s = float(spec.get("size", 90))
        off = (lt * 30 * sp) % s
        p = stroke_paint(b, float(spec.get("line", 3)))
        x = off - s
        while x < W + s:
            c.drawLine(x, 0, x, H, p)
            x += s
        y = off - s
        while y < H + s:
            c.drawLine(0, y, W, y, p)
            y += s
    elif kind == "checker":
        s = float(spec.get("size", 120))
        off = (lt * 40 * sp) % (2 * s)
        y, row = -2 * s + off, 0
        while y < H + s:
            x = -2 * s + off + (s if row % 2 else 0)
            while x < W + s:
                c.drawRect(skia.Rect.MakeXYWH(x, y, s, s), pb)
                x += 2 * s
            y += s
            row += 1
    else:
        raise ReelError(f"unknown bg pattern {kind!r}. Options: rays, stripes, dots, grid, checker")


# ---------------------------------------------------------------- layers
class Layer:
    """Base: subclasses implement size(P) and draw(c, lt, st, P). Origin = layer center."""

    def __init__(self, L, R):
        self.L, self.R = L, R

    def size(self, P):
        return (0, 0)

    def draw(self, c, lt, st, P):
        pass


class TextLayer(Layer):
    def __init__(self, L, R):
        super().__init__(L, R)
        self._lay = {}
        hl = L.get("highlight")
        if isinstance(hl, dict):
            self.hl_words = {norm(w) for w in hl.get("words", [])}
            self.hl_color = hl.get("color", "#FFE600")
        else:
            self.hl_words = {norm(w) for w in (hl or [])}
            self.hl_color = L.get("highlight_color", "#FFE600")

    def text(self, lt, P):
        return str(self.L.get("text", ""))

    def layout(self, text, P):
        L = self.L
        size = float(P("size", 80))
        key = (text, size)
        lay = self._lay.get(key)
        if lay is None:
            if len(self._lay) > 64:
                self._lay.clear()
            lay = Layout(text, L.get("font"), size, px(L.get("width", 940), self.R.W), L.get("align", "center"),
                         float(L.get("line_height", 1.15)), float(L.get("tracking", 0)), bool(L.get("upper", False)))
            self._lay[key] = lay
        return lay

    def _pad(self):
        b = self.L.get("box_pad", [36, 22])
        return (b, b * 0.6) if isinstance(b, (int, float)) else tuple(b)

    def size(self, P):
        lay = self.layout(self.text(0, P), P)
        w, h = lay.w, lay.h
        if self.L.get("box"):
            pw, ph = self._pad()
            w, h = w + 2 * pw, h + 2 * ph
        return (w, h)

    def draw(self, c, lt, st, P):
        L = self.L
        lay = self.layout(self.text(lt, P), P)
        x0, y0 = -lay.w / 2, -lay.h / 2
        if L.get("box"):
            pw, ph = self._pad()
            r = float(L.get("box_radius", 24))
            rect = skia.Rect.MakeXYWH(x0 - pw, y0 - ph, lay.w + 2 * pw, lay.h + 2 * ph)
            if st.reveal < 1 and L["_in"] and L["_in"]["type"] == "wipe":
                pass
            c.drawRRect(skia.RRect.MakeRectXY(rect, r, r), paint_for(L["box"], rect, lt))
        color = P("color", "#ffffff")
        sw = float(P("stroke", 0) or 0)
        scol = L.get("stroke_color", "#000000")
        blockrect = skia.Rect.MakeXYWH(x0, y0, lay.w, lay.h)
        g = L.get("gradient")
        if isinstance(g, list):
            g = {"gradient": g, "angle": L.get("angle", 90)}
        fill = paint_for(g, blockrect, lt) if g else fill_paint(color)
        if L.get("glow"):
            g = L["glow"]
            gc = g if isinstance(g, str) else "#ffffffcc"
            fill.setImageFilter(skia.ImageFilters.DropShadow(0, 0, 14, 14, sk(gc)))
        hlp = fill_paint(self.hl_color) if self.hl_words else None
        spk = stroke_paint(scol, sw * 2) if sw > 0 else None
        # visibility per word
        n = len(lay.placed)
        vis = [1.0] * n
        upto = None
        if st.words:
            mode, p = st.words
            if mode == "words":
                k = p * n
                vis = [max(0.0, min(1.0, (k - i) * 1.0)) for i in range(n)]
            else:
                times = L.get("_word_times") or []
                vis = [max(0.0, min(1.0, (lt - times[i]) / 0.12)) if i < len(times) else 1.0 for i in range(n)]
        if st.reveal < 1 and L["_in"] and L["_in"]["type"] == "type":
            upto = int(st.reveal * lay.nglyphs() + 0.5)
        if st.reveal < 1 and L["_in"] and L["_in"]["type"] == "wipe":
            c.clipRect(skia.Rect.MakeXYWH(x0 - 50, y0 - 50, (lay.w + 100) * st.reveal, lay.h + 100))
        for pass_ in ("stroke", "fill"):
            if pass_ == "stroke" and spk is None:
                continue
            count = 0
            for i, (w, x, y, li, gi) in enumerate(lay.placed):
                g = w.nglyphs()
                if upto is not None and count >= upto:
                    break
                blob = w.blob(upto - count if upto is not None and count + g > upto else None)
                count += g
                v = vis[i]
                if v <= 0:
                    continue
                paint = spk if pass_ == "stroke" else (hlp if hlp is not None and norm(w.text) in self.hl_words else fill)
                if v < 1:
                    k = anim.ease("outBack", v)
                    cx, cy = x0 + x + w.width / 2, y0 + y - lay.size * 0.35
                    c.save()
                    c.translate(cx, cy)
                    c.scale(k, k)
                    c.translate(-cx, -cy)
                    c.drawTextBlob(blob, x0 + x, y0 + y, paint)
                    c.restore()
                else:
                    c.drawTextBlob(blob, x0 + x, y0 + y, paint)


class CounterLayer(TextLayer):
    def text(self, lt, P):
        L = self.L
        a, b = float(L.get("from", 0)), float(L.get("to", 100))
        d = float(L.get("count_dur", max(0.3, (L["_t1"] - L["_t0"]) * 0.8)))
        v = a + (b - a) * anim.ease(L.get("ease", "outCubic"), lt / d)
        dec = int(L.get("decimals", 0))
        rmode = L.get("round", "round")
        if dec == 0 and rmode in ("ceil", "floor"):
            v = math.ceil(v - 1e-9) if rmode == "ceil" else math.floor(v + 1e-9)
        s = f"{v:,.{dec}f}" if L.get("commas", True) else f"{v:.{dec}f}"
        return f"{L.get('prefix', '')}{s}{L.get('suffix', '')}"

    def size(self, P):
        lay = self.layout(self.text(1e9, P), P)
        return (lay.w, lay.h)


class EmojiLayer(Layer):
    def __init__(self, L, R):
        super().__init__(L, R)
        self.face = next((f for f in __import__("reel.text", fromlist=["fallbacks"]).fallbacks() if f.is_emoji), None)

    def size(self, P):
        s = float(P("size", 300))
        return (s, s)

    def draw(self, c, lt, st, P):
        s = float(P("size", 300))
        ch = str(self.L.get("char", "😀"))
        if self.face is None:
            return
        w = shaped_word(ch, self.face, s * 0.8)
        asc, desc = self.face.metrics(s * 0.8)
        c.drawTextBlob(w.blob(), -w.width / 2, (asc - desc) / 2, skia.Paint(AntiAlias=True))


class ImageLayer(Layer):
    """Still or animated (GIF/WebP/APNG) image. Plan time already fetched URLs, converted exotic formats
    and applied `cutout`, so `src` is always a local file skia or the animation decoder reads."""

    def __init__(self, L, R):
        super().__init__(L, R)
        from .images import frame_count, load_anim
        self.outline = (float(L["outline"]), L.get("outline_color", "#ffffff")) if L.get("outline") else None
        self.anim = load_anim(L["src"]) if frame_count(L["src"]) > 1 else None
        if self.anim is None:
            self.im = load_image(L["src"], crop=L.get("crop"), outline=self.outline)
        else:
            self.im = self.anim.image(0.0)
        self.im2 = load_image(L["talk_src"], crop=L.get("crop"), outline=self.outline) if L.get("talk_src") else None
        self._pad = 0.0
        if self.outline and self.anim is None:
            # baked outline grew the bitmap; keep w/h referring to the picture itself
            base = load_image(L["src"], crop=L.get("crop"))
            self._pad = (self.im.width() - base.width()) / 2
            self._base = (base.width(), base.height())
        else:
            self._base = (self.im.width(), self.im.height())

    def size(self, P):
        iw, ih = self._base
        w, h = P("w", None), P("h", None)
        if w is None and h is None:
            return (iw, ih)
        if w is None:
            h = px(h, self.R.H)
            return (iw * h / ih, h)
        if h is None:
            w = px(w, self.R.W)
            return (w, ih * w / iw)
        return (px(w, self.R.W), px(h, self.R.H))

    def draw(self, c, lt, st, P):
        w, h = self.size(P)
        rect = skia.Rect.MakeXYWH(-w / 2, -h / 2, w, h)
        im = self.im
        if self.anim is not None:
            im = self.anim.image(lt * float(self.L.get("speed", 1.0)), self.L.get("play", "loop") != "once")
        talk = self.L.get("talk")
        if talk:
            e = self.R.env(self.L.get("speaker") or (talk if isinstance(talk, str) else "*"), self.R.t)
            if self.im2 is not None and e > 0.2:
                im = self.im2
            if self.im2 is None:
                c.translate(0, h / 2)
                c.scale(1 - 0.03 * e, 1 + 0.06 * e)
                c.translate(0, -h / 2)
        r = float(P("radius", 0) or 0)
        fit = self.L.get("fit", "stretch" if (self.L.get("w") is None or self.L.get("h") is None) else "cover")
        paint_filter = None
        if self._pad:  # outline baked into the bitmap: draw the grown bitmap around the rect
            k = w / self._base[0]
            kh = h / self._base[1]
            rect = skia.Rect.MakeLTRB(rect.left() - self._pad * k, rect.top() - self._pad * kh,
                                      rect.right() + self._pad * k, rect.bottom() + self._pad * kh)
        elif self.outline:
            from .images import outline_filter
            paint_filter = outline_filter(*self.outline)
        if r:
            c.save()
            c.clipRRect(skia.RRect.MakeRectXY(rect, r, r), True)
        if paint_filter is not None:
            c.saveLayer(None, skia.Paint(ImageFilter=paint_filter))
        draw_image_fit(c, im, rect, fit)
        if paint_filter is not None:
            c.restore()
        if r:
            c.restore()
        if self.L.get("border"):
            bw = float(self.L["border"])
            c.drawRRect(skia.RRect.MakeRectXY(rect, r, r), stroke_paint(self.L.get("border_color", "#ffffff"), bw))


class VideoLayer(Layer):
    def __init__(self, L, R):
        super().__init__(L, R)
        info = L["_info"]
        trim = L.get("trim") or [0, None]
        self.vin = parse_time(trim[0]) or 0.0
        self.vout = parse_time(trim[1]) if len(trim) > 1 and trim[1] is not None else info["duration"]
        w, h = self.size(None)
        self.reader = VideoReader(L["src"], w * R.scale, h * R.scale, R.fps, L.get("fit", "cover"), self.vin,
                                  self.vout, float(L.get("speed", 1.0)), bool(L.get("loop", False)))
        R.readers.append(self.reader)

    def size(self, P):
        info = self.L["_info"]
        iw, ih = info["width"], info["height"]
        w, h = self.L.get("w"), self.L.get("h")
        if w is None and h is None:
            w = 900
        if w is None:
            h = px(h, self.R.H)
            return (iw * h / ih, h)
        if h is None:
            w = px(w, self.R.W)
            return (w, ih * w / iw)
        return (px(w, self.R.W), px(h, self.R.H))

    def draw(self, c, lt, st, P):
        w, h = self.size(P)
        im = self.reader.image(int(round(lt * self.R.fps)))
        if im is None:
            return
        rect = skia.Rect.MakeXYWH(-w / 2, -h / 2, w, h)
        r = float(self.L.get("radius", 0) or 0)
        if r:
            c.save()
            c.clipRRect(skia.RRect.MakeRectXY(rect, r, r), True)
        c.drawImageRect(im, rect, SAMPLING)
        if r:
            c.restore()
        if self.L.get("border"):
            c.drawRRect(skia.RRect.MakeRectXY(rect, r, r), stroke_paint(self.L.get("border_color", "#ffffff"), float(self.L["border"])))


def star_path(r, inner, n):
    p = skia.Path()
    for i in range(n * 2):
        a = -math.pi / 2 + i * math.pi / n
        rr = r if i % 2 == 0 else r * inner
        (p.moveTo if i == 0 else p.lineTo)(rr * math.cos(a), rr * math.sin(a))
    p.close()
    return p


class ShapeLayer(Layer):
    def dims(self, P):
        sh = self.L.get("shape", "rect")
        if sh in ("circle", "ring", "star", "polygon"):
            r = float(P("r", None) or float(P("w", 200)) / 2)
            return 2 * r, 2 * r
        if sh in ("line", "arrow", "path"):
            pts = self.L.get("points", [[0, 0], [300, 0]])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            return max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
        w = px(P("w", 300), self.R.W)
        h = px(P("h", w if sh in ("heart", "triangle") else 200), self.R.H)
        return w, h

    def size(self, P):
        sh = self.L.get("shape", "rect")
        if sh in ("line", "arrow", "path"):
            return (0, 0)  # points are relative to (x, y); anchor not applied
        return self.dims(P)

    def path(self, P):
        sh = self.L.get("shape", "rect")
        w, h = self.dims(P)
        p = skia.Path()
        if sh == "rect":
            r = float(P("radius", P("r", 0)) or 0)
            p.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-w / 2, -h / 2, w, h), r, r))
        elif sh in ("circle", "ring"):
            p.addCircle(0, 0, w / 2)
        elif sh == "ellipse":
            p.addOval(skia.Rect.MakeXYWH(-w / 2, -h / 2, w, h))
        elif sh == "triangle":
            p.moveTo(0, -h / 2)
            p.lineTo(w / 2, h / 2)
            p.lineTo(-w / 2, h / 2)
            p.close()
        elif sh == "star":
            p = star_path(w / 2, float(self.L.get("inner", 0.45)), int(self.L.get("points", 5)) if isinstance(self.L.get("points"), int) else 5)
        elif sh == "polygon":
            n = int(self.L.get("sides", 6))
            for i in range(n):
                a = -math.pi / 2 + i * 2 * math.pi / n
                (p.moveTo if i == 0 else p.lineTo)(w / 2 * math.cos(a), w / 2 * math.sin(a))
            p.close()
        elif sh == "heart":
            s = w / 2
            p.moveTo(0, s * 0.95)
            p.cubicTo(-s * 1.25, s * 0.1, -s * 0.85, -s * 1.05, 0, -s * 0.45)
            p.cubicTo(s * 0.85, -s * 1.05, s * 1.25, s * 0.1, 0, s * 0.95)
            p.close()
        elif sh in ("line", "arrow", "path"):
            pts = self.L.get("points", [[0, 0], [300, 0]])
            p.moveTo(*pts[0])
            for q in pts[1:]:
                p.lineTo(*q)
            if sh == "path" and self.L.get("closed"):
                p.close()
        else:
            raise ReelError(f"unknown shape {sh!r}. Options: rect, circle, ring, ellipse, triangle, star, polygon, heart, line, arrow, path")
        return p

    def draw(self, c, lt, st, P):
        L = self.L
        sh = L.get("shape", "rect")
        path = self.path(P)
        open_shape = sh in ("line", "arrow", "ring") or (sh == "path" and not L.get("closed"))
        fill = P("fill", None if open_shape else "#ffffff")
        if L.get("gradient"):
            fill = {"gradient": L["gradient"], "angle": L.get("angle", 180)}
        stroke = P("stroke", "#ffffff" if open_shape else None)
        sw = float(P("stroke_width", 14 if open_shape else 8))
        reveal = st.reveal
        b = path.computeTightBounds()
        if fill is not None and not open_shape:
            fa = 1.0 if reveal >= 1 else max(0.0, (reveal - 0.6) / 0.4)
            if fa > 0:
                c.drawPath(path, paint_for(fill, b, lt, fa))
        if stroke is not None:
            sp = stroke_paint(stroke, sw, cap=skia.Paint.kRound_Cap if L.get("cap", "round") == "round" else skia.Paint.kButt_Cap)
            if L.get("dash"):
                sp.setPathEffect(skia.DashPathEffect.Make(list(L["dash"]), 0))
            if reveal < 1:
                sp.setPathEffect(skia.TrimPathEffect.Make(0, max(0.001, reveal)))
            c.drawPath(path, sp)
            if sh == "arrow" and reveal > 0.98:
                pts = L.get("points", [[0, 0], [300, 0]])
                (x1, y1), (x2, y2) = pts[-2], pts[-1]
                a = math.atan2(y2 - y1, x2 - x1)
                hs = float(L.get("head", sw * 3.2))
                head = skia.Path()
                head.moveTo(x2 + math.cos(a) * hs * 0.3, y2 + math.sin(a) * hs * 0.3)
                head.lineTo(x2 - math.cos(a - 0.5) * hs, y2 - math.sin(a - 0.5) * hs)
                head.lineTo(x2 - math.cos(a + 0.5) * hs, y2 - math.sin(a + 0.5) * hs)
                head.close()
                c.drawPath(head, fill_paint(stroke))
                c.drawPath(head, stroke_paint(stroke, sw * 0.5))


# ---------------------------------------------------------------- character
MOODS = ["happy", "neutral", "sad", "angry", "surprised", "excited", "smug", "scared"]


class CharacterLayer(Layer):
    """Procedural talking blob character with blink, moods, look direction and lip-sync."""

    def __init__(self, L, R):
        super().__init__(L, R)
        seed = int(L.get("seed", sum(map(ord, str(L.get("name", "x"))))))
        rng = np.random.default_rng(seed)
        t, self.blinks = rng.uniform(0.5, 2.0), []
        while t < 600:
            self.blinks.append(t)
            if rng.random() < 0.15:
                self.blinks.append(t + 0.28)
            t += rng.uniform(2.2, 4.8)
        self.blinks = np.array(self.blinks)
        name = L.get("name")
        talk = L.get("talk", True)
        if talk is False:
            self.who = None
        elif isinstance(talk, str):
            self.who = talk
        elif name and name in R.plan.env:
            self.who = name
        else:
            self.who = "*"

    def size(self, P):
        s = float(P("size", 520))
        st = self.L.get("style", "blob")
        wk = {"blob": 0.82, "round": 1.0, "square": 0.86, "ghost": 0.8, "bean": 0.6}.get(st, 0.82)
        return (s * wk, s)

    def blink_amount(self, lt):
        if self.L.get("blink", True) is False:
            return 1.0
        i = np.searchsorted(self.blinks, lt) - 1
        if i < 0:
            return 1.0
        d = lt - self.blinks[i]
        if d < 0.14:
            return max(0.08, abs(d - 0.07) / 0.07)
        return 1.0

    def draw(self, c, lt, st, P):
        L, R = self.L, self.R
        S = float(P("size", 520))
        Wb, _ = self.size(P)
        style = L.get("style", "blob")
        col = P("color", "#FFC83D")
        outline = L.get("outline", True)
        ow = S * 0.022
        ocol = darker(col, 0.55)
        mood = str(P("mood", "happy"))
        if mood not in MOODS:
            raise ReelError(f"character mood {mood!r} unknown. Options: {', '.join(MOODS)}")
        e = R.env(self.who, R.t) if self.who else 0.0
        # body motion: breathe + talk squash
        br = math.sin(lt * 2 * math.pi * 0.35) * 0.015
        sq = 0.05 * e
        bob = -S * 0.025 * e
        c.save()
        c.translate(0, S / 2)
        c.scale(1 + 0.5 * br - 0.5 * sq, 1 - br + sq)
        c.translate(0, -S / 2 + bob)
        # ground shadow (drawn unsquashed)
        body = skia.Path()
        if style == "round":
            body.addOval(skia.Rect.MakeXYWH(-Wb / 2, -S / 2, Wb, S))
        elif style == "square":
            body.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-Wb / 2, -S / 2, Wb, S), Wb * 0.2, Wb * 0.2))
        elif style == "ghost":
            body.moveTo(-Wb / 2, 0)
            body.arcTo(skia.Rect.MakeXYWH(-Wb / 2, -S / 2, Wb, Wb), 180, 180, False)
            body.lineTo(Wb / 2, S / 2 - S * 0.06)
            n = 4
            for i in range(n):
                x0 = Wb / 2 - i * Wb / n
                ph = math.sin(lt * 5 + i) * S * 0.02
                body.quadTo(x0 - Wb / n / 2, S / 2 + S * 0.05 + ph, x0 - Wb / n, S / 2 - S * 0.06)
            body.close()
        else:  # blob / bean: egg-ish capsule
            r = Wb / 2
            body.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-Wb / 2, -S / 2, Wb, S), r * 0.98, S * 0.42))
        limbs_col = col
        # feet
        if L.get("feet", style in ("blob", "bean", "square", "round")):
            for sx in (-1, 1):
                fr = skia.Rect.MakeXYWH(sx * Wb * 0.2 - S * 0.1, S / 2 - S * 0.06, S * 0.2, S * 0.1)
                c.drawOval(fr, fill_paint(darker(col, 0.8)))
                if outline:
                    c.drawOval(fr, stroke_paint(ocol, ow))
        # arms (behind body edges)
        if L.get("arms", True):
            wave = L.get("wave", False)
            for sx in (-1, 1):
                ang = 25 + math.sin(lt * 3 + sx) * 6 + e * 18 * math.sin(lt * 9)
                if wave and (sx == 1 if wave is True or wave == "right" else sx == -1):
                    ang = 130 + math.sin(lt * 10) * 25
                c.save()
                c.translate(sx * Wb * 0.44, S * 0.06)
                c.rotate(sx * -ang if sx > 0 else ang)
                arm = skia.Rect.MakeXYWH(-S * 0.045, 0, S * 0.09, S * 0.26)
                rr = skia.RRect.MakeRectXY(arm, S * 0.045, S * 0.045)
                c.drawRRect(rr, fill_paint(limbs_col))
                if outline:
                    c.drawRRect(rr, stroke_paint(ocol, ow))
                c.restore()
        c.drawPath(body, fill_paint(col))
        # shading
        c.save()
        c.clipPath(body, True)
        c.drawOval(skia.Rect.MakeXYWH(-Wb * 0.62, S * 0.12, Wb * 1.3, S * 0.7), fill_paint(darker(col, 0.86)))
        c.drawOval(skia.Rect.MakeXYWH(-Wb * 0.34, -S * 0.44, Wb * 0.3, S * 0.16), fill_paint((255, 255, 255, 70)))
        c.restore()
        if outline:
            c.drawPath(body, stroke_paint(ocol, ow))
        # face
        ey = -S * 0.1
        ex = Wb * 0.19
        er_x, er_y = S * 0.082, S * 0.1
        look = P("look", [0, 0])
        if isinstance(look, str):
            look = {"left": [-1, 0], "right": [1, 0], "up": [0, -1], "down": [0, 1], "center": [0, 0]}.get(look, [0, 0])
        bl = self.blink_amount(lt)
        if mood == "surprised" or mood == "scared":
            er_x, er_y = er_x * 1.12, er_y * 1.18
        eye_col = L.get("eye_color", "#1b1b1f")
        if L.get("glasses"):
            gp = skia.Path()
            for sx in (-1, 1):
                gp.addRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(sx * ex - S * 0.12, ey - S * 0.07, S * 0.24, S * 0.14), S * 0.04, S * 0.04))
            c.drawPath(gp, fill_paint("#111111"))
            c.drawLine(-ex + S * 0.12, ey - S * 0.03, ex - S * 0.12, ey - S * 0.03, stroke_paint("#111111", S * 0.025))
            for sx in (-1, 1):
                c.drawLine(sx * ex - S * 0.08, ey - S * 0.045, sx * ex - S * 0.02, ey - S * 0.045, stroke_paint((255, 255, 255, 120), S * 0.012))
        else:
            for sx in (-1, 1):
                cx = sx * ex
                h = er_y * bl
                if bl < 0.25:
                    c.drawLine(cx - er_x, ey, cx + er_x, ey, stroke_paint(eye_col, S * 0.018))
                    continue
                c.drawOval(skia.Rect.MakeXYWH(cx - er_x, ey - h, er_x * 2, h * 2), fill_paint("#ffffff"))
                if outline:
                    c.drawOval(skia.Rect.MakeXYWH(cx - er_x, ey - h, er_x * 2, h * 2), stroke_paint(ocol, ow * 0.6))
                pr = S * (0.05 if mood not in ("surprised", "scared") else 0.036)
                pxx = cx + float(look[0]) * er_x * 0.45
                pyy = ey + float(look[1]) * h * 0.4 + S * 0.01
                c.save()
                c.clipRect(skia.Rect.MakeXYWH(cx - er_x, ey - h, er_x * 2, h * 2))
                c.drawCircle(pxx, pyy, pr, fill_paint(eye_col))
                c.drawCircle(pxx + pr * 0.35, pyy - pr * 0.4, pr * 0.32, fill_paint("#ffffff"))
                c.restore()
                if mood == "smug":  # half-closed lids
                    c.drawRect(skia.Rect.MakeXYWH(cx - er_x - 2, ey - h - 2, er_x * 2 + 4, h * 0.9), fill_paint(col))
                    c.drawLine(cx - er_x, ey - h * 0.1, cx + er_x, ey - h * 0.1, stroke_paint(ocol, ow * 0.8))
        # brows
        bp = stroke_paint(darker(col, 0.35), S * 0.026)
        by = ey - er_y - S * 0.045
        for sx in (-1, 1):
            cx = sx * ex
            # sx * -0.07 is the inner end (toward the nose), sx * +0.06 the outer end
            if mood == "angry":  # inner ends pulled down
                c.drawLine(cx - sx * S * 0.07, by + S * 0.03, cx + sx * S * 0.06, by - S * 0.02, bp)
            elif mood in ("sad", "scared"):  # inner ends raised
                c.drawLine(cx - sx * S * 0.07, by - S * 0.025, cx + sx * S * 0.06, by + S * 0.02, bp)
            elif mood in ("surprised", "excited"):
                c.drawLine(cx - S * 0.06, by - S * 0.03, cx + S * 0.06, by - S * 0.03, bp)
            elif mood == "smug":
                c.drawLine(cx - S * 0.06, by + (S * 0.01 if sx < 0 else -S * 0.02), cx + S * 0.06, by + (S * 0.01 if sx < 0 else -S * 0.02), bp)
        # cheeks
        if L.get("cheeks", True):
            for sx in (-1, 1):
                c.drawOval(skia.Rect.MakeXYWH(sx * Wb * 0.3 - S * 0.05, S * 0.02, S * 0.1, S * 0.055), fill_paint((255, 90, 120, 80)))
        # mouth
        my = S * 0.1
        mw = S * 0.12
        dark = "#3b0d14"
        if e > 0.06:
            oh = S * (0.025 + 0.11 * e)
            owid = mw * (0.75 + 0.35 * (1 - e) if mood != "surprised" else 0.7)
            mr = skia.Rect.MakeXYWH(-owid, my - oh * 0.35, owid * 2, oh)
            c.drawOval(mr, fill_paint(dark))
            c.save()
            c.clipPath(skia.Path().addOval(mr), True)
            c.drawOval(skia.Rect.MakeXYWH(-owid * 0.6, my + oh * 0.25, owid * 1.2, oh * 0.6), fill_paint("#ff6b81"))
            c.drawRect(skia.Rect.MakeXYWH(-owid * 0.7, my - oh * 0.42, owid * 1.4, oh * 0.18), fill_paint("#ffffff"))
            c.restore()
            if outline:
                c.drawOval(mr, stroke_paint(ocol, ow * 0.7))
        else:
            mp = skia.Path()
            p = stroke_paint(dark, S * 0.024)
            if mood in ("happy", "excited"):
                if mood == "excited":
                    r = skia.Rect.MakeXYWH(-mw, my - S * 0.03, mw * 2, S * 0.1)
                    c.drawArc(r, 0, 180, True, fill_paint(dark))
                else:
                    mp.moveTo(-mw, my)
                    mp.quadTo(0, my + S * 0.07, mw, my)
                    c.drawPath(mp, p)
            elif mood == "sad":
                mp.moveTo(-mw * 0.8, my + S * 0.04)
                mp.quadTo(0, my - S * 0.03, mw * 0.8, my + S * 0.04)
                c.drawPath(mp, p)
            elif mood in ("surprised", "scared"):
                c.drawOval(skia.Rect.MakeXYWH(-S * 0.035, my - S * 0.03, S * 0.07, S * 0.08), fill_paint(dark))
            elif mood == "angry":
                mp.moveTo(-mw * 0.7, my + S * 0.02)
                mp.lineTo(mw * 0.7, my + S * 0.005)
                c.drawPath(mp, p)
            elif mood == "smug":
                mp.moveTo(-mw * 0.6, my + S * 0.01)
                mp.quadTo(mw * 0.3, my + S * 0.04, mw * 0.8, my - S * 0.03)
                c.drawPath(mp, p)
            else:
                c.drawLine(-mw * 0.55, my + S * 0.015, mw * 0.55, my + S * 0.015, p)
        # hats
        hat = L.get("hat")
        if hat:
            hc = L.get("hat_color", {"crown": "#FFD23F", "party": "#FF4FA3", "cap": "#2563EB", "tophat": "#18181b"}.get(hat, "#FF4FA3"))
            top = -S / 2
            hp = skia.Path()
            if hat == "party":
                hp.moveTo(-S * 0.16, top + S * 0.05)
                hp.lineTo(S * 0.02, top - S * 0.3)
                hp.lineTo(S * 0.18, top + S * 0.04)
                hp.close()
                c.drawPath(hp, fill_paint(hc))
                c.drawPath(hp, stroke_paint(darker(hc), ow))
                c.drawCircle(S * 0.02, top - S * 0.3, S * 0.04, fill_paint("#FFE600"))
            elif hat == "crown":
                pts = [(-0.2, 0.04), (-0.2, -0.16), (-0.1, -0.06), (0, -0.2), (0.1, -0.06), (0.2, -0.16), (0.2, 0.04)]
                hp.moveTo(pts[0][0] * S, top + pts[0][1] * S)
                for a, b in pts[1:]:
                    hp.lineTo(a * S, top + b * S)
                hp.close()
                c.drawPath(hp, fill_paint(hc))
                c.drawPath(hp, stroke_paint(darker(hc), ow))
            elif hat == "cap":
                c.drawArc(skia.Rect.MakeXYWH(-Wb * 0.42, top - S * 0.02, Wb * 0.84, S * 0.32), 180, 180, True, fill_paint(hc))
                c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-Wb * 0.05, top + S * 0.1, Wb * 0.55, S * 0.05), S * 0.02, S * 0.02), fill_paint(darker(hc, 0.75)))
            elif hat == "tophat":
                c.drawRect(skia.Rect.MakeXYWH(-S * 0.14, top - S * 0.26, S * 0.28, S * 0.3), fill_paint(hc))
                c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(-S * 0.24, top + S * 0.02, S * 0.48, S * 0.05), S * 0.02, S * 0.02), fill_paint(hc))
                c.drawRect(skia.Rect.MakeXYWH(-S * 0.14, top - S * 0.02, S * 0.28, S * 0.04), fill_paint("#dc2626"))
        c.restore()


# ---------------------------------------------------------------- particles
class ParticlesLayer(Layer):
    PALETTE = ["#FF4D4D", "#FFC53D", "#3DD68C", "#3DA9FF", "#B26BFF", "#FF7AD9", "#FFFFFF"]

    def __init__(self, L, R):
        super().__init__(L, R)
        self.mode = L.get("mode", "confetti")
        if self.mode not in ("confetti", "rain", "snow", "bubbles", "sparkles", "burst"):
            raise ReelError(f"particles mode {self.mode!r} unknown. Options: confetti, burst, rain, snow, bubbles, sparkles")
        n = int(L.get("count", {"confetti": 120, "burst": 24, "rain": 40, "snow": 90, "bubbles": 30, "sparkles": 40}[self.mode]))
        rng = np.random.default_rng(int(L.get("seed", 1)))
        self.n = n
        self.u = rng.random((n, 8))
        self.colors = [rgba(c) for c in L.get("colors", self.PALETTE)]
        self.emoji = L.get("emoji") or L.get("char")
        self.face = None
        if self.emoji:
            from .text import fallbacks
            self.face = next((f for f in fallbacks() if f.is_emoji), None)

    def size(self, P):
        return (0, 0)

    def _emoji(self, c, x, y, s, rot, alpha):
        w = shaped_word(self.emoji, self.face, s)
        c.save()
        c.translate(x, y)
        c.rotate(rot)
        p = skia.Paint(AntiAlias=True)
        p.setAlphaf(alpha)
        c.drawTextBlob(w.blob(), -w.width / 2, s * 0.35, p)
        c.restore()

    def draw(self, c, lt, st, P):
        L, R = self.L, self.R
        W, H = R.W, R.H
        u = self.u
        sp = float(L.get("speed", 1.0))
        size = float(L.get("size", 26 if not self.emoji else 70))
        mode = self.mode
        ldur = L["_t1"] - L["_t0"]
        if mode in ("confetti", "burst"):
            spread = math.radians(float(L.get("spread", 70 if mode == "confetti" else 360)))
            g = float(L.get("gravity", 1700 if mode == "confetti" else 900))
            life = float(L.get("life", 2.6))
            for i in range(self.n):
                delay = u[i, 7] * 0.12
                t = lt - delay
                if t <= 0:
                    continue
                a = -math.pi / 2 + (u[i, 0] - 0.5) * spread
                v = (0.45 + 0.55 * u[i, 1]) * 1700 * sp * (0.6 if mode == "burst" else 1)
                drag = 1.6
                k = (1 - math.exp(-drag * t)) / drag
                x = v * math.cos(a) * k
                y = v * math.sin(a) * k + 0.5 * g * t * t * 0.55
                fade = max(0.0, min(1.0, (life - t) / 0.6))
                if fade <= 0:
                    continue
                rot = (u[i, 2] - 0.5) * 900 * t
                if self.emoji:
                    self._emoji(c, x, y, size * (0.7 + 0.6 * u[i, 3]), rot * 0.3, fade)
                    continue
                col = self.colors[int(u[i, 4] * len(self.colors)) % len(self.colors)]
                c.save()
                c.translate(x, y)
                c.rotate(rot)
                c.scale(1, abs(math.cos(t * (4 + 6 * u[i, 5]))))
                w = size * (0.6 + 0.6 * u[i, 3])
                c.drawRect(skia.Rect.MakeXYWH(-w / 2, -w * 0.3, w, w * 0.6), fill_paint(col, fade))
                c.restore()
            return
        area = L.get("area", [0, 0, W, H])
        ax, ay, aw, ah = (px(area[0], W), px(area[1], H), px(area[2], W), px(area[3], H))
        c.save()
        c.resetMatrix()
        c.scale(R.scale, R.scale)
        a_in = min(1.0, lt / 0.5) * min(1.0, (ldur - lt) / 0.5) * st.alpha
        for i in range(self.n):
            col = self.colors[int(u[i, 4] * len(self.colors)) % len(self.colors)]
            s = size * (0.5 + 0.8 * u[i, 3])
            if mode == "rain":
                vy = (500 + 500 * u[i, 1]) * sp
                y = ay - 120 + ((lt + u[i, 2] * 10) * vy) % (ah + 240)
                x = ax + u[i, 0] * aw + math.sin(lt * 2 + i) * 20
                if self.emoji:
                    self._emoji(c, x, y, s, math.sin(lt * 3 + i) * 20, a_in)
                else:
                    c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x - s * 0.15, y - s, s * 0.3, s * 2), s * 0.15, s * 0.15), fill_paint(col, a_in))
            elif mode == "snow":
                vy = (60 + 120 * u[i, 1]) * sp
                y = ay - 40 + ((lt + u[i, 2] * 30) * vy) % (ah + 80)
                x = ax + u[i, 0] * aw + math.sin(lt * (0.5 + u[i, 5]) + i) * 40
                if self.emoji:
                    self._emoji(c, x, y, s, lt * 30 * (u[i, 6] - 0.5), a_in)
                else:
                    c.drawCircle(x, y, s * 0.3, fill_paint(L.get("colors", ["#ffffff"])[0] if L.get("colors") else "#ffffff", a_in * (0.5 + 0.5 * u[i, 6])))
            elif mode == "bubbles":
                vy = (120 + 160 * u[i, 1]) * sp
                y = ay + ah + 60 - ((lt + u[i, 2] * 20) * vy) % (ah + 120)
                x = ax + u[i, 0] * aw + math.sin(lt * 1.5 + i) * 25
                if self.emoji:
                    self._emoji(c, x, y, s, 0, a_in)
                else:
                    c.drawCircle(x, y, s * 0.6, stroke_paint(col if L.get("colors") else "#ffffffaa", 3, a_in))
            elif mode == "sparkles":
                ph = (lt * (0.8 + u[i, 1]) * sp + u[i, 2]) % 1.0
                k = math.sin(ph * math.pi)
                x = ax + u[i, 0] * aw
                y = ay + u[i, 5] * ah
                if self.emoji:
                    self._emoji(c, x, y, s * k, 0, a_in * k)
                else:
                    c.save()
                    c.translate(x, y)
                    c.rotate(ph * 90)
                    c.drawPath(star_path(s * k, 0.25, 4), fill_paint(col if L.get("colors") else "#fff6b0", a_in))
                    c.restore()
        c.restore()


class ProgressLayer(Layer):
    def draw(self, c, lt, st, P):
        R, L = self.R, self.L
        c.resetMatrix()
        c.scale(R.scale, R.scale)
        h = float(L.get("height", 12))
        y = 0 if L.get("pos", "top") == "top" else R.H - h
        if L.get("bg"):
            c.drawRect(skia.Rect.MakeXYWH(0, y, R.W, h), fill_paint(L["bg"]))
        f = max(0.0, min(1.0, R.t / max(R.plan.total, 0.01)))
        r = float(L.get("radius", 0))
        c.drawRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(0, y, R.W * f, h), r, r), fill_paint(P("color", "#FF3B30")))


def _model_layer(L, R):
    from .three import Model3DLayer  # imports moderngl only when a project has 3D layers
    return Model3DLayer(L, R)


LAYERS = {"text": TextLayer, "counter": CounterLayer, "emoji": EmojiLayer, "image": ImageLayer, "video": VideoLayer,
          "shape": ShapeLayer, "character": CharacterLayer, "particles": ParticlesLayer, "progress": ProgressLayer,
          "model": _model_layer, "text3d": _model_layer}

ANCHORS = {"center": (0.5, 0.5), "top": (0.5, 0), "bottom": (0.5, 1), "left": (0, 0.5), "right": (1, 0.5),
           "top-left": (0, 0), "top-right": (1, 0), "bottom-left": (0, 1), "bottom-right": (1, 1)}


# ---------------------------------------------------------------- captions
class Captions:
    def __init__(self, cfg, plan, R):
        self.cfg, self.plan, self.R = cfg, plan, R
        self._lay = {}
        self._tag = {}
        self.starts = [ch["start"] for ch in plan.chunks]
        self.speakers = cfg.get("_speakers") or {}

    def cfg_for(self, ch):
        """Caption style for one chunk: the global style + its speaker's overrides (cast.<name>.caption)."""
        o = self.speakers.get(ch.get("speaker"))
        return {**self.cfg, **o} if o else self.cfg

    def layout(self, k):
        lay = self._lay.get(k)
        if lay is None:
            c = self.cfg_for(self.plan.chunks[k])
            lay = Layout(self.plan.chunks[k]["text"], c["font"], float(c["size"]), px(c.get("width", 920), self.R.W),
                         "center", 1.12, 0, bool(c.get("upper", True)), float(c.get("word_space", 1.3)))
            self._lay[k] = lay
        return lay

    def draw_tag(self, c, cfg, cx, top):
        """Speaker name pill centered above the caption block (`captions.tags`)."""
        label = str(cfg.get("label", ""))
        if not label:
            return
        size = float(cfg["size"]) * 0.42
        lay = self._tag.get((label, size))
        if lay is None:
            lay = self._tag[(label, size)] = Layout(label, "Poppins Black", size, 2000, "center", 1.0, 1.5, True, 1.2)
        padx, pady = size * 0.55, size * 0.28
        w, h = lay.w + 2 * padx, lay.asc + lay.desc * 0.4 + 2 * pady
        rect = skia.Rect.MakeXYWH(cx - w / 2, top - h - size * 0.75, w, h)
        col = cfg.get("tag_color") or cfg.get("highlight") or "#ffffff"
        c.drawRRect(skia.RRect.MakeRectXY(rect, h / 2, h / 2), stroke_paint("#000000", max(4.0, size * 0.22)))
        c.drawRRect(skia.RRect.MakeRectXY(rect, h / 2, h / 2), fill_paint(col))
        r, g, b, _ = rgba(col)
        ink = "#111111" if (0.299 * r + 0.587 * g + 0.114 * b) > 140 else "#ffffff"
        for w_, x, y, li, gi in lay.placed:
            c.drawTextBlob(w_.blob(), rect.left() + padx + x, rect.top() + pady + y, fill_paint(ink))

    def draw(self, c, t):
        import bisect
        k = bisect.bisect_right(self.starts, t) - 1
        if k < 0:
            return
        ch = self.plan.chunks[k]
        if not (ch["start"] <= t < ch["end"]):
            return
        cfg = self.cfg_for(ch)
        lay = self.layout(k)
        style = cfg["style"]
        cx = px(cfg.get("x", "50%"), self.R.W)
        cy = px(cfg.get("y", "70%"), self.R.H)
        x0, y0 = cx - lay.w / 2, cy - lay.h / 2
        age = t - ch["start"]
        pop = anim.ease("outBack", min(1.0, age / 0.14))
        k_s = 0.86 + 0.14 * pop
        active = -1
        for i, w in enumerate(ch["words"]):
            if w["start"] <= t + 0.03:
                active = i
        c.save()
        c.translate(cx, cy)
        c.scale(k_s, k_s)
        c.translate(-cx, -cy)
        if self.cfg.get("tags") and ch.get("speaker") is not None:
            self.draw_tag(c, cfg, cx, y0)
        sw = float(cfg.get("stroke", 0) or 0)
        spk = stroke_paint(cfg.get("stroke_color", "#000000"), sw * 2) if sw else None
        base = fill_paint(cfg.get("color", "#ffffff"))
        hl = cfg.get("highlight")
        hlp = fill_paint(hl) if hl else base
        shadow = skia.Paint(AntiAlias=True, Color=skia.Color(0, 0, 0, 110),
                            ImageFilter=skia.ImageFilters.Blur(8, 8))
        if style == "minimal":
            for w, x, y, li, gi in lay.placed:
                c.drawTextBlob(w.blob(), x0 + x + 3, y0 + y + 5, shadow)
        if style == "box" and 0 <= active < len(lay.placed):
            w, x, y, li, gi = lay.placed[active]
            pad = lay.size * 0.16
            rect = skia.Rect.MakeXYWH(x0 + x - pad, y0 + y - lay.asc * 0.82 - pad * 0.4, w.width + 2 * pad, lay.asc * 0.82 + lay.desc * 0.5 + pad * 1.2)
            c.drawRRect(skia.RRect.MakeRectXY(rect, pad * 0.8, pad * 0.8), fill_paint(hl or "#7C3AED"))
        for pass_ in ("stroke", "fill"):
            if pass_ == "stroke" and spk is None:
                continue
            for i, (w, x, y, li, gi) in enumerate(lay.placed):
                if style == "single" and i != active:
                    continue
                if pass_ == "stroke":
                    if style == "box" and i == active:
                        continue
                    paint = spk
                elif style == "karaoke":
                    paint = hlp if i <= active else base
                elif style in ("bold", "pop", "single"):
                    paint = hlp if i == active else base
                else:
                    paint = base
                if style in ("bold", "pop") and i == active:
                    wa = t - ch["words"][i]["start"]
                    kk = 1 + 0.12 * anim.ease("outBack", min(1, max(0, wa) / 0.12)) if style == "pop" else 1.05
                    wx, wy = x0 + x + w.width / 2, y0 + y - lay.size * 0.35
                    c.save()
                    c.translate(wx, wy)
                    c.scale(kk, kk)
                    c.translate(-wx, -wy)
                    c.drawTextBlob(w.blob(), x0 + x, y0 + y, paint)
                    c.restore()
                elif style == "single":
                    wa = t - ch["words"][i]["start"]
                    kk = 0.7 + 0.3 * anim.ease("outBack", min(1, max(0, wa) / 0.12))
                    wx, wy = cx, y0 + y - lay.size * 0.35
                    c.save()
                    c.translate(wx, wy)
                    c.scale(kk, kk)
                    c.translate(-wx, -wy)
                    c.drawTextBlob(w.blob(), cx - w.width / 2, y0 + y, paint)
                    c.restore()
                else:
                    c.drawTextBlob(w.blob(), x0 + x, y0 + y, paint)
        c.restore()
