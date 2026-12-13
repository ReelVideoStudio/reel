"""Importing images: any format, URLs, EXIF orientation, animated GIF/WebP/APNG, cutouts, outlines, crops.

Decoding order: skia (PNG JPG WebP GIF BMP ICO WBMP, applies EXIF rotation) -> ImageMagick (HEIC AVIF JXL
TIFF PSD ...) -> ffmpeg. Anything skia cannot read is converted once to a cached PNG, so render workers
only ever open plain files. URLs are downloaded once into the cache.
"""
from __future__ import annotations

import bisect
import os
import re
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import skia

from .util import FF, MODELS, ReelError, cache_dir, file_sig, log, run, sha

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".webp", ".gif", ".bmp", ".ico", ".svg", ".heic", ".heif",
              ".avif", ".tif", ".tiff", ".psd", ".jxl", ".tga", ".dds", ".exr", ".hdr", ".ppm", ".pgm", ".pbm",
              ".qoi", ".apng", ".jp2", ".xcf", ".wbmp"}
MODEL_EXTS = {".glb", ".gltf", ".obj", ".stl", ".fbx", ".ply", ".dae", ".blend", ".usd", ".usda", ".usdc",
              ".usdz", ".abc", ".x3d", ".wrl", ".3ds"}
SKIA_EXTS = {".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".webp", ".gif", ".bmp", ".ico", ".wbmp"}


def is_url(s) -> bool:
    return isinstance(s, str) and re.match(r"^https?://", s.strip(), re.I) is not None


def fetch(url: str) -> Path:
    """Download a URL once into the cache and return the local path."""
    url = url.strip()
    name = Path(urllib.parse.urlparse(url).path).name or "download"
    ext = Path(name).suffix.lower()
    out = cache_dir("web") / f"{sha(url)}{ext if len(ext) <= 6 else ''}"
    if out.exists() and out.stat().st_size > 0:
        return out
    log(f"[reel] downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) reel/1.1"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
            ctype = r.headers.get("Content-Type", "")
    except Exception as e:
        raise ReelError(f"download failed: {url}: {e}")
    if not ext:  # pick an extension from the content type so decoders can sniff it
        ext = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "image/gif": ".gif",
               "image/svg+xml": ".svg", "image/avif": ".avif", "image/heic": ".heic",
               "model/gltf-binary": ".glb"}.get(ctype.split(";")[0].strip(), "")
        out = out.with_suffix(ext) if ext else out
    tmp = out.with_suffix(out.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(out)
    return out


def _sniff_ext(path: Path) -> str:
    """Real format from magic bytes (downloads and misnamed files)."""
    with open(path, "rb") as f:
        h = f.read(32)
    if h.startswith(b"\x89PNG"):
        return ".png"
    if h[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if h[:4] == b"RIFF" and h[8:12] == b"WEBP":
        return ".webp"
    if h[:6] in (b"GIF87a", b"GIF89a"):
        return ".gif"
    if h[4:8] == b"ftyp":
        brand = h[8:12]
        return ".avif" if brand in (b"avif", b"avis") else ".heic"
    if h[:4] == b"glTF":
        return ".glb"
    if h.lstrip()[:5] in (b"<?xml", b"<svg ") or b"<svg" in h:
        return ".svg"
    return path.suffix.lower()


def _convert_to_png(path: Path) -> Path:
    """HEIC/AVIF/TIFF/PSD/JXL/... -> cached PNG (ImageMagick, auto-oriented; ffmpeg as fallback)."""
    out = cache_dir("images") / f"{sha('conv', file_sig(path))}.png"
    if out.exists():
        return out
    errs = []
    if shutil.which("magick"):
        src = f"{path}[0]"  # first layer/frame (PSD, multi-page TIFF)
        try:
            run(["magick", src, "-auto-orient", "-flatten" if path.suffix.lower() == ".psd" else "+repage", out])
            return out
        except ReelError as e:
            errs.append(str(e)[-300:])
    try:
        run(FF + ["-i", path, "-frames:v", "1", "-pix_fmt", "rgba", out])
        return out
    except ReelError as e:
        errs.append(str(e)[-300:])
    raise ReelError(f"cannot decode image {path}: " + " | ".join(errs))


def prepare(src, base: Path | None = None) -> str:
    """Plan-time: resolve a user `src` (path or URL) to a local file the renderer can open directly."""
    if is_url(src):
        p = fetch(src)
    else:
        from .util import resolve_path
        p = resolve_path(src, base if base is not None else Path.cwd())
        if not p.exists():
            raise ReelError(f"file not found: {p}")
    ext = {".jpeg": ".jpg", ".jpe": ".jpg", ".jfif": ".jpg", ".apng": ".png"}.get(p.suffix.lower(), p.suffix.lower())
    real = _sniff_ext(p)
    if real not in SKIA_EXTS | {".svg"}:
        return str(_convert_to_png(p))  # HEIC, AVIF, TIFF, PSD, JXL, ...
    if real != ext:
        # extensionless/misnamed download: give it the right suffix (animation + SVG checks use it)
        q = cache_dir("images") / f"{sha('ext', file_sig(p))}{real}"
        if not q.exists():
            shutil.copy(p, q)
        return str(q)
    return str(p)


# ---------------------------------------------------------------- static decode (+ cache per process)
_static: dict = {}


def _load_svg(path, target_px=1600):
    dom = skia.SVGDOM.MakeFromStream(skia.Stream.MakeFromFile(str(path)))
    if dom is None:
        raise ReelError(f"cannot parse SVG {path}")
    sz = dom.containerSize()
    w, h = (sz.width() or 512), (sz.height() or 512)
    k = target_px / max(w, h)
    surf = skia.Surface(int(w * k), int(h * k))
    c = surf.getCanvas()
    c.clear(skia.Color(0, 0, 0, 0))
    c.scale(k, k)
    dom.setContainerSize(skia.Size(w, h))
    dom.render(c)
    return surf.makeImageSnapshot()


def decode(path) -> skia.Image:
    path = str(path)
    if path.lower().endswith(".svg"):
        return _load_svg(path)
    data = skia.Data.MakeFromFileName(path)
    im = skia.Image.MakeFromEncoded(data) if data is not None else None
    if im is None:
        im = skia.Image.MakeFromEncoded(skia.Data.MakeFromFileName(str(_convert_to_png(Path(path)))))
    if im is None:
        raise ReelError(f"cannot decode image {path}")
    return im.makeRasterImage()


def to_array(im: skia.Image) -> np.ndarray:
    """skia image -> (h, w, 4) uint8 RGBA, straight alpha."""
    return im.toarray(colorType=skia.kRGBA_8888_ColorType, alphaType=skia.kUnpremul_AlphaType)


def from_array(a: np.ndarray) -> skia.Image:
    return skia.Image.fromarray(np.ascontiguousarray(a), colorType=skia.kRGBA_8888_ColorType,
                                alphaType=skia.kUnpremul_AlphaType)


def load_static(path, blur=0.0, crop=None, outline=None) -> skia.Image:
    """Decoded, optionally cropped / blurred / outlined image, cached per process."""
    key = (str(path), blur, repr(crop), repr(outline))
    im = _static.get(key)
    if im is None:
        im = decode(path)
        if crop:
            im = crop_image(im, crop)
        if outline:
            im = outline_image(im, *outline)
        if blur > 0:
            surf = skia.Surface(im.width(), im.height())
            p = skia.Paint(ImageFilter=skia.ImageFilters.Blur(blur, blur, skia.TileMode.kClamp))
            surf.getCanvas().drawImage(im, 0, 0, skia.SamplingOptions(), p)
            im = surf.makeImageSnapshot()
        im = im.withDefaultMipmaps()
        if len(_static) > 64:
            _static.clear()
        _static[key] = im
    return im


def crop_image(im: skia.Image, crop) -> skia.Image:
    """crop: [x, y, w, h] in source pixels or percent strings."""
    from .util import px
    if len(crop) != 4:
        raise ReelError(f"crop needs [x, y, w, h], got {crop!r}")
    W, H = im.width(), im.height()
    x, y = px(crop[0], W), px(crop[1], H)
    w, h = px(crop[2], W), px(crop[3], H)
    r = skia.IRect.MakeXYWH(int(max(0, x)), int(max(0, y)), int(min(W - max(0, x), w)), int(min(H - max(0, y), h)))
    if r.width() <= 0 or r.height() <= 0:
        raise ReelError(f"crop {crop!r} is outside the {W}x{H} image")
    return im.makeSubset(r).makeRasterImage()


def outline_filter(width, color, input=None):
    """Image filter: rounded `width`-px outline of the alpha shape in `color`, drawn behind the source."""
    from .draw import sk
    sigma = max(0.5, width / 1.84)
    blur = skia.ImageFilters.Blur(sigma, sigma, skia.TileMode.kDecal, input)
    c4 = skia.Color4f(sk(color))
    # alpha' = clamp(alpha * 24 - 0.6): solid where the blurred alpha is > ~0.03, anti-aliased edge
    m = [0, 0, 0, 0, c4.fR,
         0, 0, 0, 0, c4.fG,
         0, 0, 0, 0, c4.fB,
         0, 0, 0, 24 * c4.fA, -0.6 * c4.fA]
    halo = skia.ImageFilters.ColorFilter(skia.ColorFilters.Matrix(m), blur)
    return skia.ImageFilters.Merge([halo, input])


def outline_image(im: skia.Image, width, color="#ffffff") -> skia.Image:
    pad = int(width * 1.6 + 4)
    surf = skia.Surface(im.width() + 2 * pad, im.height() + 2 * pad)
    c = surf.getCanvas()
    c.clear(skia.Color(0, 0, 0, 0))
    c.drawImage(im, pad, pad, skia.SamplingOptions(), skia.Paint(ImageFilter=outline_filter(width, color)))
    return surf.makeImageSnapshot()


# ---------------------------------------------------------------- animated images
class Anim:
    """Animated GIF / WebP / APNG frames (straight RGBA arrays) with their timing."""

    def __init__(self, frames, durations):
        self.frames = frames
        self.dur = [max(0.02, d) for d in durations]
        self.starts = list(np.cumsum([0.0] + self.dur[:-1]))
        self.total = float(sum(self.dur))
        self._ims: dict = {}
        self.w, self.h = frames[0].shape[1], frames[0].shape[0]

    def index(self, t, loop=True):
        if loop:
            t %= self.total
        else:
            t = min(max(0.0, t), self.total - 1e-6)
        return max(0, bisect.bisect_right(self.starts, t) - 1)

    def image(self, t, loop=True) -> skia.Image:
        i = self.index(t, loop)
        im = self._ims.get(i)
        if im is None:
            im = from_array(self.frames[i]).withDefaultMipmaps()
            if len(self._ims) > 400:
                self._ims.clear()
            self._ims[i] = im
        return im


_anims: dict = {}
MAX_ANIM_BYTES = 600_000_000


def frame_count(path) -> int:
    p = str(path)
    if not p.lower().endswith((".gif", ".webp", ".png", ".apng")):
        return 1
    if p.lower().endswith((".png", ".apng")):
        with open(p, "rb") as f:
            head = f.read(4096)
        return 2 if b"acTL" in head else 1  # APNG control chunk comes before the first IDAT
    data = skia.Data.MakeFromFileName(p)
    codec = skia.Codec.MakeFromData(data) if data is not None else None
    n = codec.getFrameCount() if codec is not None else 1
    del codec, data
    return n


def load_anim(path) -> Anim:
    key = str(path)
    a = _anims.get(key)
    if a is None:
        a = _decode_skia(key) if not key.lower().endswith((".png", ".apng")) else None
        if a is None:
            a = _decode_ffmpeg(key)
        _anims[key] = a
    return a


def _decode_skia(path):
    data = skia.Data.MakeFromFileName(path)  # keep alive while the codec is in use (codec borrows it)
    codec = skia.Codec.MakeFromData(data)
    if codec is None:
        return None
    n = codec.getFrameCount()
    info = codec.getInfo().makeColorType(skia.kRGBA_8888_ColorType).makeAlphaType(skia.kUnpremul_AlphaType)
    w, h = info.width(), info.height()
    if n * w * h * 4 > MAX_ANIM_BYTES:
        return None  # ffmpeg path downscales
    fis = codec.getFrameInfo()
    frames, durs = [], []
    for i in range(n):
        req = fis[i].fRequiredFrame
        buf = frames[req].copy() if 0 <= req < len(frames) else np.zeros((h, w, 4), np.uint8)
        o = skia.Codec.Options()
        o.fFrameIndex = i
        o.fPriorFrame = req if 0 <= req < len(frames) else -1
        r = codec.getPixels(info, buf, info.minRowBytes(), o)
        if r not in (skia.Codec.Result.kSuccess, skia.Codec.Result.kIncompleteInput):
            if not frames:
                return None
            break
        frames.append(buf)
        durs.append((fis[i].fDuration or 100) / 1000.0)
    del codec, data
    return Anim(frames, durs) if frames else None


def _decode_ffmpeg(path):
    import json
    import subprocess
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=duration_time,pkt_duration_time:stream=width,height",
             "-of", "json", path])
    info = json.loads(r.stdout)
    st = (info.get("streams") or [{}])[0]
    w, h = int(st.get("width", 0)), int(st.get("height", 0))
    durs = []
    for fr in info.get("frames", []):
        d = fr.get("duration_time") or fr.get("pkt_duration_time") or 0.1
        durs.append(float(d))
    if not w or not durs:
        raise ReelError(f"cannot decode animation {path}")
    k = min(1.0, (MAX_ANIM_BYTES / (len(durs) * w * h * 4)) ** 0.5)
    ow, oh = max(2, int(w * k)), max(2, int(h * k))
    vf = f"scale={ow}:{oh}," if k < 1 else ""
    p = subprocess.run(FF + ["-i", path, "-fps_mode", "passthrough", "-vf", vf + "format=rgba", "-f", "rawvideo", "-"],
                       capture_output=True)
    raw = np.frombuffer(p.stdout, np.uint8)
    n = len(raw) // (ow * oh * 4)
    if n == 0:
        raise ReelError(f"cannot decode animation {path}")
    frames = [raw[i * ow * oh * 4:(i + 1) * ow * oh * 4].reshape(oh, ow, 4) for i in range(n)]
    durs = (durs + [durs[-1]] * n)[:n]
    return Anim(frames, durs)


# ---------------------------------------------------------------- background removal
CUTOUT_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"
_cut_sess = None


def _cutout_session():
    global _cut_sess
    if _cut_sess is None:
        d = MODELS / "cutout"
        d.mkdir(parents=True, exist_ok=True)
        m = d / "isnet-general-use.onnx"
        if not m.exists():
            log("[reel] downloading background-removal model isnet-general-use (176 MB, one time)...")
            run(["curl", "-sfL", "-o", str(m) + ".part", CUTOUT_URL])
            os.replace(str(m) + ".part", m)
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 2)
        _cut_sess = ort.InferenceSession(str(m), so, providers=["CPUExecutionProvider"])
    return _cut_sess


def _resize(arr: np.ndarray, w, h) -> np.ndarray:
    im = from_array(arr)
    surf = skia.Surface(w, h)
    surf.getCanvas().clear(skia.Color(0, 0, 0, 0))
    surf.getCanvas().drawImageRect(im, skia.Rect.MakeWH(w, h), skia.SamplingOptions(skia.CubicResampler.Mitchell()))
    return to_array(surf.makeImageSnapshot())


def cutout(path) -> Path:
    """Remove the background (ISNet, local ONNX) -> cached PNG with alpha. ~1-2 s per image on CPU."""
    path = Path(path)
    out = cache_dir("cutout") / f"{sha('cut1', file_sig(path))}.png"
    if out.exists():
        return out
    if frame_count(path) > 1:
        raise ReelError(f"cutout works on still images, not animations: {path}")
    im = decode(path)
    rgba = to_array(im)
    H, W = rgba.shape[:2]
    S = 1024
    x = _resize(rgba, S, S)[..., :3].astype(np.float32) / 255.0
    x = (x - 0.5) / 1.0
    x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
    sess = _cutout_session()
    log(f"[reel] cutout {path.name} ...")
    pred = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    lo, hi = float(pred.min()), float(pred.max())
    pred = (pred - lo) / max(1e-6, hi - lo)
    m = np.zeros((S, S, 4), np.uint8)
    m[..., 3] = (np.clip(pred, 0, 1) * 255).astype(np.uint8)
    alpha = _resize(m, W, H)[..., 3].astype(np.float32) / 255.0
    alpha = np.clip((alpha - 0.08) / 0.84, 0, 1)  # firm up the matte a little
    res = rgba.copy()
    res[..., 3] = (alpha * (rgba[..., 3] / 255.0) * 255).astype(np.uint8)
    # trim empty borders so w/h/anchors refer to the subject
    ys, xs = np.nonzero(res[..., 3] > 8)
    if len(xs):
        pad = 4
        y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
        res = res[y0:y1, x0:x1]
    from_array(res).save(str(out), skia.kPNG)
    return out


# ---------------------------------------------------------------- import (CLI)
def save_image(im: skia.Image, out: Path, quality=92):
    out.parent.mkdir(parents=True, exist_ok=True)
    fmt = skia.kJPEG if out.suffix.lower() in (".jpg", ".jpeg") else skia.kWEBP if out.suffix.lower() == ".webp" else skia.kPNG
    if fmt == skia.kJPEG:
        surf = skia.Surface(im.width(), im.height())
        surf.getCanvas().clear(skia.ColorWHITE)
        surf.getCanvas().drawImage(im, 0, 0)
        im = surf.makeImageSnapshot()
    data = im.encodeToData(fmt, quality)
    if data is None:
        raise ReelError(f"cannot encode {out}")
    out.write_bytes(bytes(data))
    return out


def has_alpha(im: skia.Image) -> bool:
    a = to_array(im)[..., 3]
    return bool((a < 250).any())


def downscale(im: skia.Image, max_px) -> skia.Image:
    w, h = im.width(), im.height()
    k = max_px / max(w, h)
    if not max_px or k >= 1:
        return im
    nw, nh = max(1, int(w * k)), max(1, int(h * k))
    surf = skia.Surface(nw, nh)
    surf.getCanvas().clear(skia.Color(0, 0, 0, 0))
    surf.getCanvas().drawImageRect(im.withDefaultMipmaps(), skia.Rect.MakeWH(nw, nh),
                                   skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear))
    return surf.makeImageSnapshot()


def expand_sources(srcs) -> list:
    """Files, directories (non-recursive), globs and URLs -> list of str."""
    import glob
    out = []
    for s in srcs:
        if is_url(s):
            out.append(s)
            continue
        p = Path(os.path.expanduser(s))
        if p.is_dir():
            out += sorted(str(q) for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTS | MODEL_EXTS)
        elif any(ch in s for ch in "*?["):
            out += sorted(glob.glob(os.path.expanduser(s)))
        else:
            out.append(s)
    return out


def safe_stem(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-.")
    return s[:60] or "image"


def _unique(out: Path, taken: set | None) -> Path:
    """Don't let two sources of one import run (cat.png + cat.jpg) overwrite each other."""
    if taken is None:
        return out
    k, cand = 2, out
    while cand in taken:
        cand = out.with_name(f"{out.stem}-{k}{out.suffix}")
        k += 1
    taken.add(cand)
    return cand


def import_one(src, dest: Path, do_cutout=False, outline=None, max_px=2160, name=None, taken=None) -> dict:
    """Copy/convert one image or 3D model into dest. Returns info for the CLI to print."""
    local = Path(prepare(src)) if not _is_model_src(src) else (fetch(src) if is_url(src) else Path(os.path.expanduser(src)))
    if not local.exists():
        raise ReelError(f"file not found: {src}")
    stem = safe_stem(name or (Path(urllib.parse.urlparse(src).path).stem if is_url(src) else Path(src).stem))
    ext = _sniff_ext(local) if local.suffix == "" else local.suffix.lower()
    if ext in MODEL_EXTS or _sniff_ext(local) == ".glb":
        from .three import ensure_native_model
        out = _unique(dest / f"{stem}.glb", taken)
        if ext == ".glb" or _sniff_ext(local) == ".glb":
            shutil.copy(local, out)
        else:
            shutil.copy(ensure_native_model(local, force_glb=True), out)
        from .three import model_info
        return {"kind": "model", "path": out, **model_info(out)}
    if ext == ".svg" and not do_cutout and not outline:
        out = _unique(dest / f"{stem}.svg", taken)
        shutil.copy(local, out)
        im = decode(out)
        return {"kind": "image", "path": out, "w": im.width(), "h": im.height(), "alpha": True, "frames": 1}
    n = frame_count(local)
    if n > 1:
        if do_cutout or outline:
            log(f"[reel] {Path(str(src)).name}: animated, copying as-is (cutout/outline apply to stills; "
                "use the layer's `outline` key for animations)")
        a = load_anim(str(local))
        out = _unique(dest / f"{stem}{ext if ext in ('.gif', '.webp', '.png', '.apng') else '.gif'}", taken)
        shutil.copy(local, out)
        return {"kind": "image", "path": out, "w": a.w, "h": a.h, "alpha": True, "frames": len(a.frames),
                "duration": round(a.total, 2)}
    if do_cutout:
        local = cutout(local)
    im = decode(local)
    im = downscale(im, max_px)
    if outline:
        im = outline_image(im, outline, "#ffffff")
    alpha = has_alpha(im)
    out = _unique(dest / f"{stem}{'.png' if alpha else '.jpg'}", taken)
    save_image(im, out)
    return {"kind": "image", "path": out, "w": im.width(), "h": im.height(), "alpha": alpha, "frames": 1}


def _is_model_src(src) -> bool:
    s = str(src).lower().split("?")[0]
    return any(s.endswith(e) for e in MODEL_EXTS)
