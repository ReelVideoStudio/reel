"""Frame renderer + parallel chunked encoding + preview sheets."""
from __future__ import annotations

import contextlib
import math
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import skia

from . import anim, mix
from .draw import ANCHORS, ANIMATABLE, LAYERS, Captions, VideoReader, draw_bg, fill_paint
from .util import FF, ReelError, log, px, resolve_path, run


class Renderer:
    def __init__(self, plan, scale=1.0):
        self.plan = plan
        self.scale = scale
        self.W, self.H, self.fps = plan.W, plan.H, plan.fps
        self.pw, self.ph = int(round(plan.W * scale)) // 2 * 2, int(round(plan.H * scale)) // 2 * 2
        self.readers = []
        self.t = 0.0
        self._objs = {}
        self._scene_readers = {}
        self.captions = Captions(plan.captions, plan, self) if plan.captions else None
        self._off = None

    def path(self, p):
        return str(resolve_path(p, self.plan.base))

    def env(self, who, t):
        return self.plan.env_at(who or "*", t)

    def obj(self, L):
        k = id(L)
        o = self._objs.get(k)
        if o is None:
            o = self._objs[k] = LAYERS[L["type"]](L, self)
        return o

    # ------------------------------------------------------------ layers
    def draw_layer(self, c, L, t):
        if L["type"] == "captions":
            return
        lt = t - L["_t0"]
        ldur = L["_t1"] - L["_t0"]
        st = anim.evaluate(L, lt, ldur, self.W, self.H)
        kfa = L.get("anim") or {}

        def P(name, default=None):
            if name in kfa:
                return anim.keyframes(kfa[name], lt, default)
            v = L.get(name, default)
            if name in ANIMATABLE and isinstance(v, list) and v and isinstance(v[0], (list, tuple)) \
                    and len(v[0]) >= 2 and isinstance(v[0][0], (int, float)):
                return anim.keyframes(v, lt, default)
            return v

        alpha = float(P("opacity", 1.0)) * st.alpha
        if alpha <= 0.003:
            return
        o = self.obj(L)
        x = px(P("x", "50%"), self.W) + st.dx
        y = px(P("y", "50%"), self.H) + st.dy
        s = float(P("scale", 1.0))
        sx = s * float(P("sx", 1.0)) * st.sx
        sy = s * float(P("sy", 1.0)) * st.sy
        if abs(sx) < 1e-4 or abs(sy) < 1e-4:
            return
        rot = float(P("rot", 0.0)) + st.rot
        c.save()
        c.translate(x, y)
        w, h = o.size(P)
        if not getattr(o, "is3d", False):
            rx = float(P("rx", 0) or 0) + st.rx
            ry = float(P("ry", 0) or 0) + st.ry
            if rx or ry:  # 2.5D: tilt the flat layer in perspective around its anchor point
                from .three import perspective_m44
                d = float(L.get("perspective") or max(500.0, 1.8 * max(abs(w * sx), abs(h * sy))))
                c.concat(perspective_m44(rx, ry, d))
        if rot:
            c.rotate(rot)
        if L.get("flip"):
            sx = -sx
        c.scale(sx, sy)
        ax, ay = ANCHORS.get(L.get("anchor", "center"), (0.5, 0.5))
        if (ax, ay) != (0.5, 0.5):
            c.translate((0.5 - ax) * w, (0.5 - ay) * h)
        blur = float(P("blur", 0) or 0) + st.blur
        shadow = L.get("shadow") if not getattr(o, "is3d", False) else None  # 3D layers draw their own (fast) shadow
        layer = alpha < 0.999 or blur > 0.1 or shadow or L.get("blend")
        if layer:
            p = skia.Paint()
            p.setAlphaf(alpha)
            f = None
            if blur > 0.1:
                f = skia.ImageFilters.Blur(blur, blur)
            if shadow:
                sd = shadow if isinstance(shadow, dict) else {}
                col = sd.get("color", "#000000aa")
                from .draw import sk
                ds = skia.ImageFilters.DropShadow(float(sd.get("dx", 0)), float(sd.get("dy", 10)),
                                                  float(sd.get("blur", 16)), float(sd.get("blur", 16)), sk(col), f)
                f = ds
            if f is not None:
                p.setImageFilter(f)
            if L.get("blend"):
                modes = {"add": skia.BlendMode.kPlus, "screen": skia.BlendMode.kScreen, "multiply": skia.BlendMode.kMultiply,
                         "overlay": skia.BlendMode.kOverlay}
                p.setBlendMode(modes.get(L["blend"], skia.BlendMode.kSrcOver))
            bounds = None
            m = 60 + blur * 3 + (float(shadow.get("blur", 16)) * 3 if isinstance(shadow, dict) else (60 if shadow else 0))
            if isinstance(shadow, dict):
                m += max(abs(float(shadow.get("dx", 0))), abs(float(shadow.get("dy", 10))))
            if getattr(o, "is3d", False):
                r = o.bounds(P, lt, st)
                if r is not None:
                    bounds = r.makeOutset(m, m)
            elif w and h:
                bounds = skia.Rect.MakeXYWH(-w / 2 - m, -h / 2 - m, w + 2 * m, h + 2 * m)
            c.saveLayer(bounds, p)
            o.draw(c, lt, st, P)
            c.restore()
        else:
            o.draw(c, lt, st, P)
        c.restore()

    # ------------------------------------------------------------ scenes
    def scene_reader(self, sc):
        r = self._scene_readers.get(sc["idx"])
        if r is None:
            v = sc["video"]
            r = VideoReader(v["src"], self.pw, self.ph, self.fps, v["fit"], v["in"], v["out"], v["speed"], v["loop"])
            self._scene_readers[sc["idx"]] = r
            self.readers.append(r)
        return r

    def camera(self, c, cam, lt):
        """Scene camera: zoom / pan / rot / shake keyframes + punch-ins at cue times."""
        z = float(anim.keyframes(cam.get("zoom", 1.0), lt, 1.0))
        for tp in cam.get("_punch", ()):
            d = lt - tp
            if 0 <= d < 1.2:
                z *= 1 + float(cam.get("punch_amount", 0.08)) * min(1.0, d / 0.05) * math.exp(-d / 0.22)
        x = float(anim.keyframes(cam.get("x", 0.0), lt, 0.0))
        y = float(anim.keyframes(cam.get("y", 0.0), lt, 0.0))
        r = float(anim.keyframes(cam.get("rot", 0.0), lt, 0.0))
        sh = float(anim.keyframes(cam.get("shake", 0.0), lt, 0.0))
        if sh:
            x += sh * (math.sin(lt * 71.3) + math.sin(lt * 43.1)) / 2
            y += sh * (math.sin(lt * 57.7) + math.sin(lt * 37.9)) / 2
        rx = float(anim.keyframes(cam.get("rx", 0.0), lt, 0.0))
        ry = float(anim.keyframes(cam.get("ry", 0.0), lt, 0.0))
        if z == 1.0 and not (x or y or r or rx or ry):
            return
        c.translate(self.W / 2 + x, self.H / 2 + y)
        if rx or ry:
            from .three import perspective_m44
            d = float(cam.get("perspective", 2.2 * self.H))
            c.concat(perspective_m44(rx, ry, d))
            if cam.get("cover", True):  # zoom just enough that the tilted frame still fills the screen
                for ang, half in ((ry, self.W / 2), (rx, self.H / 2)):
                    a = math.radians(min(abs(ang), 80))
                    z *= (d + half * math.sin(a)) / (d * math.cos(a))
        if r:
            c.rotate(r)
        c.scale(z, z)
        c.translate(-self.W / 2, -self.H / 2)

    def draw_scene(self, c, sc, t):
        lt = t - sc["start"]
        cam = sc.get("camera")
        if cam:
            c.save()
            c.clear(skia.ColorBLACK)
            self.camera(c, cam, lt)
        draw_bg(c, sc["bg"], lt, sc["dur"], self)
        if sc["video"]:
            im = self.scene_reader(sc).image(int(round(lt * self.fps)))
            if im is not None:
                c.drawImageRect(im, skia.Rect.MakeWH(self.W, self.H),
                                skia.SamplingOptions(skia.FilterMode.kLinear))
        if sc.get("dim"):
            c.drawRect(skia.Rect.MakeWH(self.W, self.H), fill_paint((0, 0, 0, int(255 * float(sc["dim"])))))
        for L in sc["layers"]:
            if L["_t0"] <= t < L["_t1"]:
                self.draw_layer(c, L, t)
        if cam:
            c.restore()

    def offscreen(self, i):
        if self._off is None:
            self._off = [skia.Surface(self.pw, self.ph, skia.kRGBA_8888_ColorType) for _ in range(2)]
        return self._off[i]

    def render(self, c, t):
        """Draw the full frame at time t onto canvas c (pixel space)."""
        self.t = t
        plan = self.plan
        c.save()
        scenes = plan.scenes
        cur = None
        for sc in scenes:
            if sc["start"] <= t < sc["end"]:
                cur = sc
                break
        if cur is None and scenes and t >= scenes[-1]["end"]:
            cur = scenes[-1]
        if cur is None:
            c.clear(skia.ColorBLACK)
            c.scale(self.scale, self.scale)
            draw_bg(c, plan.bg, t, plan.total, self)
        else:
            tr = cur["transition"]
            td = tr["dur"]
            prev = scenes[cur["idx"] - 1] if cur["idx"] > 0 else None
            if prev is not None and tr["type"] not in ("none", "cut") and t < cur["start"] + td:
                p = anim.ease(tr.get("ease", "inOutCubic"), (t - cur["start"]) / td)
                ta = prev["end"] - 0.5 / self.fps
                sa, sb = self.offscreen(0), self.offscreen(1)
                for surf, sc, tt in ((sa, prev, ta), (sb, cur, t)):
                    cc = surf.getCanvas()
                    cc.save()
                    cc.clear(skia.ColorBLACK)
                    cc.scale(self.scale, self.scale)
                    self.draw_scene(cc, sc, tt)
                    cc.restore()
                compose(c, tr["type"], p, sa.makeImageSnapshot(), sb.makeImageSnapshot(), self.pw, self.ph)
                c.scale(self.scale, self.scale)
            else:
                c.clear(skia.ColorBLACK)
                c.scale(self.scale, self.scale)
                self.draw_scene(c, cur, t)
        for L in plan.layers:
            if L["_t0"] <= t < L["_t1"] and L["type"] != "progress":
                self.draw_layer(c, L, t)
        if self.captions:
            self.captions.draw(c, t)
        for L in plan.layers:
            if L["_t0"] <= t < L["_t1"] and L["type"] == "progress":
                self.draw_layer(c, L, t)
        c.restore()

    def close(self):
        for r in self.readers:
            r.close()


def compose(c, kind, p, A, B, W, H):
    lin = skia.SamplingOptions(skia.FilterMode.kLinear)
    pa = skia.Paint()

    near = skia.SamplingOptions(skia.FilterMode.kNearest)

    def img(im, x=0, y=0, alpha=1.0, scale=1.0, blur=0):
        q = skia.Paint()
        q.setAlphaf(alpha)
        if blur > 0.5:
            q.setImageFilter(skia.ImageFilters.Blur(blur, 0.1))
        if scale == 1.0:  # pure translation: integer pixels + nearest = plain blit (40x faster than bilinear)
            c.drawImage(im, round(x), round(y), near, q)
            return
        c.save()
        c.translate(W / 2 + x, H / 2 + y)
        c.scale(scale, scale)
        c.drawImage(im, -W / 2, -H / 2, lin, q)
        c.restore()

    c.clear(skia.ColorBLACK)
    if kind == "fade":
        img(B)
        img(A, alpha=1 - p)
    elif kind == "slide-left":
        img(A)
        img(B, x=(1 - p) * W)
    elif kind == "slide-right":
        img(A)
        img(B, x=-(1 - p) * W)
    elif kind == "slide-up":
        img(A)
        img(B, y=(1 - p) * H)
    elif kind == "slide-down":
        img(A)
        img(B, y=-(1 - p) * H)
    elif kind == "push-left":
        img(A, x=-p * W)
        img(B, x=(1 - p) * W)
    elif kind == "push-up":
        img(A, y=-p * H)
        img(B, y=(1 - p) * H)
    elif kind == "whip":
        b = math.sin(p * math.pi) * 60
        img(A, x=-p * W, blur=b)
        img(B, x=(1 - p) * W, blur=b)
    elif kind == "zoom":
        img(B, scale=0.85 + 0.15 * p, alpha=min(1, p * 1.5))
        img(A, scale=1 + 0.5 * p, alpha=1 - p)
    elif kind == "wipe":
        img(A)
        c.save()
        c.clipRect(skia.Rect.MakeXYWH(0, 0, W * p, H))
        img(B)
        c.restore()
    elif kind == "circle":
        img(A)
        c.save()
        path = skia.Path()
        path.addCircle(W / 2, H / 2, math.hypot(W, H) / 2 * p)
        c.clipPath(path, True)
        img(B)
        c.restore()
    elif kind in ("cube", "cube-up", "flip", "flip-up"):
        from .three import orient, translate
        vert = kind.endswith("-up")
        persp = np.eye(4)
        persp[3, 2] = -1.0 / (2.2 * max(W, H))
        S = np.diag([1.0, -1.0, 1.0, 1.0])

        def face(im, ang, depth, dim):
            R = orient(ang, 0, 0) if vert else orient(0, ang, 0)
            M = translate(W / 2, H / 2, 0) @ S @ persp @ translate(0, 0, -depth) @ R @ translate(0, 0, depth) @ S \
                @ translate(-W / 2, -H / 2, 0)
            c.save()
            c.concat(skia.M44.Rows(*[tuple(float(v) for v in M[i]) for i in range(4)]))
            c.drawImage(im, 0, 0, lin)
            if dim > 0.01:
                c.drawRect(skia.Rect.MakeWH(W, H), fill_paint((0, 0, 0, int(255 * min(1.0, dim)))))
            c.restore()
        if kind.startswith("cube"):
            e = (H if vert else W) / 2
            # one cube turning: the new scene comes round from the right (cube-up: from below)
            a_ang, b_ang = 90 * p, -90 * (1 - p)
            if vert:
                a_ang, b_ang = -90 * p, 90 * (1 - p)
            face(A, a_ang, e, p * 0.6)
            face(B, b_ang, e, (1 - p) * 0.6)
        else:
            if p < 0.5:
                face(A, (90 if not vert else -90) * (p * 2), 0, p)
            else:
                face(B, (-90 if not vert else 90) * (1 - (p - 0.5) * 2), 0, (1 - p))
    elif kind == "flash":
        if p < 0.5:
            img(A)
            c.drawRect(skia.Rect.MakeWH(W, H), fill_paint((255, 255, 255, int(255 * p * 2))))
        else:
            img(B)
            c.drawRect(skia.Rect.MakeWH(W, H), fill_paint((255, 255, 255, int(255 * (1 - p) * 2))))
    else:
        img(B)


# ---------------------------------------------------------------- encoding
def encoder_args(quality, fps, gpu):
    color = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    if gpu:
        return (["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=nv12,hwupload", "-c:v", "h264_vaapi",
                 "-qp", "20" if quality != "draft" else "28", "-g", str(fps * 2)] + color, ["-vaapi_device", gpu_device()])
    preset, crf = {"draft": ("ultrafast", "27"), "final": ("veryfast", "18"), "high": ("medium", "17")}[quality]
    return (["-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=bicubic,format=yuv420p", "-c:v", "libx264",
             "-preset", preset, "-crf", crf, "-g", str(fps * 2), "-threads", "3"] + color, [])


def gpu_device():
    """VAAPI render node for --gpu: $REEL_VAAPI_DEVICE, else the GPU with the most VRAM (a discrete card
    beats an iGPU on AMD; sysfs reports VRAM for amdgpu), else the first render node."""
    env = os.environ.get("REEL_VAAPI_DEVICE")
    if env:
        return env
    best, best_vram = None, -1
    for d in sorted(Path("/dev/dri").glob("renderD*")):
        try:
            vram = int(Path(f"/sys/class/drm/{d.name}/device/mem_info_vram_total").read_text().strip())
        except (OSError, ValueError):
            vram = 0
        if vram > best_vram:
            best, best_vram = str(d), vram
    return best or "/dev/dri/renderD128"


_G: dict = {}


@contextlib.contextmanager
def _hide_main():
    """Stop spawned workers from re-importing the caller's __main__ script.

    With the 'spawn' start method every child re-executes the parent's main script; a script calling
    render_video() without an `if __name__ == "__main__"` guard would then recurse (fork bomb). Workers
    only need reel.render, so hide __main__'s file/spec while the pool starts."""
    m = sys.modules.get("__main__")
    saved = {k: getattr(m, k) for k in ("__file__", "__spec__") if m is not None and hasattr(m, k)}
    try:
        if m is not None:
            if "__file__" in saved:
                delattr(m, "__file__")
            m.__spec__ = None
        yield
    finally:
        for k, v in saved.items():
            setattr(m, k, v)


def _init_worker(plan, scale, quality, gpu):
    os.environ["REEL_QUIET"] = "1"
    R = Renderer(plan, scale)
    buf = np.zeros((R.ph, R.pw, 4), np.uint8)
    surf = skia.Surface(buf, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
    _G.update(R=R, buf=buf, surf=surf, quality=quality, gpu=gpu, plan=plan)


def _chunk(job):
    f0, f1, out = job
    R, buf, plan = _G["R"], _G["buf"], _G["plan"]
    c = _G["surf"].getCanvas()
    venc, pre = encoder_args(_G["quality"], plan.fps, _G["gpu"])
    cmd = FF + pre + ["-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{R.pw}x{R.ph}", "-r", str(plan.fps), "-i", "-"] \
        + venc + ["-an", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in range(f0, f1):
            R.render(c, f / plan.fps)
            proc.stdin.write(buf.data)
        proc.stdin.close()
        err = proc.stderr.read().decode(errors="replace")
        if proc.wait() != 0:
            raise ReelError(f"encoder failed: {err[-1500:]}")
    finally:
        if proc.poll() is None:
            proc.kill()
    return f1 - f0


def render_video(plan, out, quality="final", workers=None, gpu=False, t_from=None, t_to=None, open_after=False):
    t_start = time.time()
    scale = 0.5 if quality == "draft" else 1.0
    fps = plan.fps
    a = int(round((t_from or 0) * fps))
    b = int(round((t_to if t_to is not None else plan.total) * fps))
    b = max(a + 1, b)
    nframes = b - a
    workers = workers or (max(1, min((os.cpu_count() or 4) - 2, 10)) if gpu else max(1, min((os.cpu_count() or 4) // 2, 8)))
    workers = max(1, min(workers, nframes // 20 or 1))
    # ~3 chunks per worker so heavy sections (video decode, blur transitions) spread out
    nchunks = max(workers, min(workers * 3, nframes // 24))
    tmp = Path(tempfile.mkdtemp(prefix="reel-"))
    try:
        bounds = [a + (nframes * i) // nchunks for i in range(nchunks + 1)]
        jobs = [(bounds[i], bounds[i + 1], str(tmp / f"seg{i:04d}.mp4")) for i in range(nchunks) if bounds[i + 1] > bounds[i]]
        ctx = mp.get_context("spawn")
        with _hide_main():
            pool = ctx.Pool(workers, initializer=_init_worker, initargs=(plan, scale, quality, gpu))
        with pool:
            res = pool.map_async(_chunk, jobs, chunksize=1)
            wav = tmp / "mix.wav"
            mix.mix(plan, wav, t0=a / fps, t1=b / fps)
            af = mix.loudnorm_filter(wav)
            res.get()
        lst = tmp / "list.txt"
        lst.write_text("".join(f"file '{j[2]}'\n" for j in jobs))
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = FF + ["-f", "concat", "-safe", "0", "-i", lst, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy"]
        if af:
            cmd += ["-af", af]
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", "-shortest", out]
        run(cmd)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    dt = time.time() - t_start
    log(f"[reel] rendered {out} ({nframes / fps:.1f}s @ {fps}fps, {nframes} frames) in {dt:.1f}s "
        f"[{nframes / max(dt, 1e-6):.0f} fps, {workers} workers{', gpu' if gpu else ''}]")
    return out


def render_frames(plan, times, scale=0.5):
    R = Renderer(plan, scale)
    out = []
    try:
        for t in times:
            buf = np.zeros((R.ph, R.pw, 4), np.uint8)
            surf = skia.Surface(buf, colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kPremul_AlphaType)
            R.render(surf.getCanvas(), max(0.0, min(t, plan.total - 1e-3)))
            out.append(surf.makeImageSnapshot())
    finally:
        R.close()
    return out


def safe_overlay(im):
    """Tint the areas the YouTube Shorts player UI covers (title/description, action buttons, top bar)."""
    w, h = im.width(), im.height()
    S = skia.Surface(w, h)
    c = S.getCanvas()
    c.drawImage(im, 0, 0)
    p = fill_paint((255, 40, 40, 70))
    c.drawRect(skia.Rect.MakeXYWH(0, 0, w, h * 0.07), p)            # top bar
    c.drawRect(skia.Rect.MakeXYWH(0, h * 0.80, w, h * 0.20), p)     # title / channel / description
    c.drawRect(skia.Rect.MakeXYWH(w * 0.86, h * 0.45, w * 0.14, h * 0.35), p)  # like/comment/share buttons
    q = skia.Paint(AntiAlias=True, Color=skia.Color(255, 60, 60, 200), Style=skia.Paint.kStroke_Style, StrokeWidth=2)
    c.drawRect(skia.Rect.MakeXYWH(w * 0.06, h * 0.07, w * 0.80, h * 0.73), q)
    return S.makeImageSnapshot()


def contact_sheet(images, labels, out, cols=4):
    from .text import Layout
    n = len(images)
    cols = min(cols, n)
    rows = math.ceil(n / cols)
    w, h = images[0].width(), images[0].height()
    tw = min(w, 360)
    th = int(h * tw / w)
    pad, lab = 10, 34
    S = skia.Surface(cols * (tw + pad) + pad, rows * (th + pad + lab) + pad)
    c = S.getCanvas()
    c.clear(skia.Color(24, 24, 28))
    lp = fill_paint("#ffffff")
    for i, (im, label) in enumerate(zip(images, labels)):
        x = pad + (i % cols) * (tw + pad)
        y = pad + (i // cols) * (th + pad + lab)
        c.drawImageRect(im, skia.Rect.MakeXYWH(x, y + lab, tw, th), skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear))
        L = Layout(label, "Poppins SemiBold", 22)
        for wd, wx, wy, *_ in L.placed:
            c.drawTextBlob(wd.blob(), x + wx, y + wy + 2, lp)
    S.makeImageSnapshot().save(str(out), skia.kPNG)
    return out
