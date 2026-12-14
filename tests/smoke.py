"""End-to-end smoke tests. Run: tests/run.sh from the repo (~15 s with models cached; first run downloads them)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("REEL_QUIET", "1")

from reel import anim, music, sfx  # noqa: E402
from reel.plan import Cue, build, write_srt  # noqa: E402
from reel.render import render_frames, render_video  # noqa: E402
from reel.text import Layout  # noqa: E402
from reel.util import ReelError, measure_lufs, media_info, parse_ranges, parse_time, px, rgba  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(("  ok   " if cond else "  FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


def section(t):
    print(f"\n== {t}", flush=True)



def _frame(tmp, layers, t=0.5, bg="#000000", dur=1.0, name="f.json"):
    """Render one full-res frame of a scene-less project -> (H, W, 4) uint8 array."""
    import numpy as np
    import skia
    p = tmp / name
    p.write_text(json.dumps({"duration": dur, "bg": bg, "layers": layers}))
    im = render_frames(build(p, quiet=True), [t], 1.0)[0]
    return np.asarray(im.toarray(colorType=skia.kRGBA_8888_ColorType))


def _glb(path):
    """Minimal GLB: one textured quad (red|blue texture) with a material, written by hand."""
    import struct as st
    import numpy as np
    import skia
    s = skia.Surface(64, 32)
    c = s.getCanvas()
    c.drawRect(skia.Rect.MakeXYWH(0, 0, 32, 32), skia.Paint(Color=skia.ColorRED))
    c.drawRect(skia.Rect.MakeXYWH(32, 0, 32, 32), skia.Paint(Color=skia.ColorBLUE))
    png = bytes(s.makeImageSnapshot().encodeToData(skia.kPNG, 100))
    pos = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
    idx = np.array([0, 1, 2, 0, 2, 3], np.uint16)
    blobs = [pos.tobytes(), uv.tobytes(), idx.tobytes(), png + b"\0" * (-len(png) % 4)]
    offs = np.cumsum([0] + [len(b) for b in blobs]).tolist()
    js = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
          "nodes": [{"mesh": 0, "rotation": [0, 0, 0, 1]}],
          "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
          "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 1},
                         "extensions": {"KHR_materials_unlit": {}}}],
          "extensionsUsed": ["KHR_materials_unlit"],
          "textures": [{"source": 0}], "images": [{"bufferView": 3, "mimeType": "image/png"}],
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, -1, 0], "max": [1, 1, 0]},
                        {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
                        {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}],
          "bufferViews": [{"buffer": 0, "byteOffset": offs[i], "byteLength": len(blobs[i])} for i in range(4)],
          "buffers": [{"byteLength": offs[-1]}]}
    jb = json.dumps(js).encode()
    jb += b" " * (-len(jb) % 4)
    binb = b"".join(blobs)
    out = b"glTF" + st.pack("<II", 2, 12 + 8 + len(jb) + 8 + len(binb))
    out += st.pack("<II", len(jb), 0x4E4F534A) + jb + st.pack("<II", len(binb), 0x004E4942) + binb
    Path(path).write_bytes(out)


def test_voices(tmp):
    import numpy as np
    import skia
    p = tmp / "voices.json"
    p.write_text(json.dumps({
        "cast": {"bob": {"voice": "am_michael", "caption": "#ff0000"}, "amy": {"voice": "af_bella"}},
        "captions": {"style": "bold", "speakers": True, "tags": True},
        "scenes": [{"say": "bob: Population: one.\nAMY: Hi Bob,\nhow are you?", "bg": "#000000"},
                   {"say": "Status: plain narration.", "voice": "bf_emma", "bg": "#000000"}]}))
    plan = build(p, quiet=True)
    s0 = [w for w in plan.words if w["scene"] == 0]
    spk = [w["speaker"] for w in s0]
    check("script shorthand: one line per cast name", spk == ["bob"] * 2 + ["amy"] * 5 and s0[0]["w"] == "Population:",
          " ".join(f"{w['w']}/{w['speaker']}" for w in s0))
    s1 = [w for w in plan.words if w["scene"] == 1]
    check("colons without a cast name stay text", s1[0]["w"] == "Status:" and s1[0]["speaker"] is None)
    check("caption chunks never mix speakers", all(len({w["speaker"] for w in c["words"]}) == 1 for c in plan.chunks))
    sp = plan.captions["_speakers"]
    check("per-speaker caption colors (explicit + auto)", sp["bob"]["highlight"] == "#ff0000"
          and sp["amy"]["highlight"] not in (None, "#ff0000") and sp["amy"]["label"] == "AMY", str(sp))
    write_srt(plan, tmp / "voices.srt")
    srt = (tmp / "voices.srt").read_text()
    check("srt speaker labels", "[BOB] Population:" in srt and "[AMY]" in srt, srt[:120].replace("\n", " | "))
    # amy's active word is drawn in her auto color, and a name tag pill appears above the caption
    amy = next(w for w in s0 if w["speaker"] == "amy")
    im = render_frames(plan, [amy["start"] + 0.05], 1.0)[0]
    a = np.asarray(im.toarray(colorType=skia.kRGBA_8888_ColorType))[..., :3].astype(int)
    r, g, b, _ = rgba(sp["amy"]["highlight"])
    hit = (np.abs(a - [r, g, b]).sum(axis=2) < 40)
    rows = np.nonzero(hit.any(axis=1))[0]
    check("speaker color + tag drawn", hit.sum() > 500 and rows.max() - rows.min() > 80,
          f"{hit.sum()} px over rows {rows.min() if len(rows) else -1}-{rows.max() if len(rows) else -1}")


def test_images(tmp):
    import numpy as np
    from reel import images
    d = tmp / "img"
    d.mkdir()
    a = images.load_anim(str(HERE / "anim.gif"))
    check("gif frames + timing", len(a.frames) == 6 and abs(a.total - 0.75) < 0.05, f"{len(a.frames)} frames {a.total:.2f}s")
    ff = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(HERE / "anim.gif")]
    subprocess.run(ff + ["-loop", "0", str(d / "anim.webp")], check=True)
    subprocess.run(ff + ["-plays", "0", "-f", "apng", str(d / "anim.png")], check=True)
    check("animated webp", len(images.load_anim(str(d / "anim.webp")).frames) == 6)
    check("apng", images.frame_count(str(d / "anim.png")) > 1 and len(images.load_anim(str(d / "anim.png")).frames) == 6)
    # EXIF orientation 6 (rotate 90): a 200x100 jpeg must come out 100x200
    import skia
    s = skia.Surface(200, 100)
    s.getCanvas().clear(skia.ColorRED)
    jpg = bytes(s.makeImageSnapshot().encodeToData(skia.kJPEG, 90))
    import struct as st
    tiff = b"MM\x00\x2a" + st.pack(">I", 8) + st.pack(">H", 1) + st.pack(">HHIHH", 0x0112, 3, 1, 6, 0) + st.pack(">I", 0)
    app1 = b"Exif\x00\x00" + tiff
    (d / "rot6.jpg").write_bytes(jpg[:2] + b"\xff\xe1" + st.pack(">H", len(app1) + 2) + app1 + jpg[2:])
    im = images.decode(images.prepare(d / "rot6.jpg"))
    check("EXIF orientation applied", (im.width(), im.height()) == (100, 200), f"{im.width()}x{im.height()}")
    if shutil.which("magick"):
        subprocess.run(["magick", str(HERE / "bg.jpg"), "-resize", "160x100", str(d / "photo.heic")], check=True)
        p = images.prepare(d / "photo.heic")
        im = images.decode(p)
        check("HEIC via ImageMagick", p.endswith(".png") and im.width() == 160, p)
    # extensionless file (like a URL download) is sniffed
    shutil.copy(HERE / "anim.gif", d / "noext")
    check("format sniffing", images.prepare(d / "noext").endswith(".gif"))
    base = images.load_static(str(HERE / "face.png"))
    out = images.load_static(str(HERE / "face.png"), outline=(10, "#ffffff"))
    check("sticker outline grows image", out.width() > base.width() + 15)
    cut = images.MODELS / "cutout" / "isnet-general-use.onnx"
    if cut.exists():
        p = images.cutout(HERE / "face.png")
        arr = images.to_array(images.decode(p))
        check("cutout -> alpha PNG", arr[..., 3].min() < 20 and arr[..., 3].max() > 230, str(p.name))
    # animated image layer: frames differ over time; bg blur fit renders
    f0 = _frame(tmp, [{"type": "image", "src": str(HERE / "anim.gif"), "w": 400}], t=0.05, name="g0.json")
    f1 = _frame(tmp, [{"type": "image", "src": str(HERE / "anim.gif"), "w": 400}], t=0.45, name="g1.json")
    check("animated GIF layer advances", np.abs(f0.astype(int) - f1.astype(int)).mean() > 1.0)


def test_3d(tmp):
    import numpy as np
    from reel import three
    try:
        info = three.gl_info()
        check("OpenGL 4 context (EGL)", True, info)
    except Exception as e:
        check("OpenGL 4 context (EGL)", False, str(e))
        return
    # every primitive renders something
    names = list(three.PRIMITIVES)
    layers = [{"type": "model", "model": n, "size": 150, "x": 120 + (i % 5) * 210, "y": 150 + (i // 5) * 260}
              for i, n in enumerate(names)]
    f = _frame(tmp, layers, name="prims.json")
    empty = [n for i, n in enumerate(names)
             if f[150 + (i // 5) * 260 - 50:150 + (i // 5) * 260 + 50, 120 + (i % 5) * 210 - 50:120 + (i % 5) * 210 + 50, :3].max() < 30]
    check(f"{len(names)} primitives render", not empty, f"empty: {empty}" if empty else "")

    # orientation: white face, red sides. +ry shows the right side, +rx shows the top
    sq = tmp / "white.png"
    import skia
    s = skia.Surface(64, 64)
    s.getCanvas().clear(skia.ColorWHITE)
    s.makeImageSnapshot().save(str(sq), skia.kPNG)

    def centroids(**rot):
        fr = _frame(tmp, [{"type": "model", "image": str(sq), "w": 400, "depth": 120, "side_color": "#ff0000",
                           "light": "flat", **rot}], name="o.json")
        r, g, b = fr[..., 0].astype(int), fr[..., 1].astype(int), fr[..., 2].astype(int)
        red = (r > 150) & (g < 80) & (b < 80)
        white = (r > 200) & (g > 200) & (b > 200)
        ys, xs = np.nonzero(red)
        yw, xw = np.nonzero(white)
        return (xs.mean() - xw.mean(), ys.mean() - yw.mean()) if len(xs) and len(xw) else (0, 0)
    dx, _ = centroids(ry=40)
    check("+ry shows the right side", dx > 20, f"side - face x = {dx:.0f}px")
    _, dy = centroids(rx=40)
    check("+rx shows the top", dy < -20, f"side - face y = {dy:.0f}px")
    # 2D layer tilt: +ry brings the right edge forward (taller)
    fr = _frame(tmp, [{"type": "shape", "shape": "rect", "w": 600, "h": 300, "fill": "#ffffff", "ry": 35}], name="t.json")
    col = (fr[..., 0] > 128).sum(axis=0)
    xs = np.nonzero(col)[0]
    check("2D perspective tilt", col[xs.max() - 5] > col[xs.min() + 5] + 20, f"left {col[xs.min() + 5]} right {col[xs.max() - 5]}")

    # loaders
    _glb(tmp / "quad.glb")
    ms = three.load_prepared(three.prepare_model(tmp / "quad.glb"))
    check("glTF/GLB loader (texture + material)", len(ms) == 1 and ms[0].mat.get("tex") is not None and ms[0].ntris() == 2)
    fr = _frame(tmp, [{"type": "model", "src": str(tmp / "quad.glb"), "size": 600, "light": "flat"}], name="q.json")
    left, right = fr[960, 540 - 150, :3], fr[960, 540 + 150, :3]
    check("glTF texture renders (red|blue)", left[0] > 200 and left[2] < 60 and right[2] > 200 and right[0] < 60,
          f"{left} {right}")
    (tmp / "img").mkdir(exist_ok=True)
    obj = tmp / "img" / "tetra.obj"
    obj.write_text("mtllib tetra.mtl\nv 0 1 0\nv -1 -1 1\nv 1 -1 1\nv 0 -1 -1\nusemtl Green\nf 1 2 3\nf 1 3 4\nf 1 4 2\nf 2 4 3\n")
    (tmp / "img" / "tetra.mtl").write_text("newmtl Green\nKd 0.1 0.8 0.2\n")
    ms = three.load_prepared(three.prepare_model(obj))
    check("OBJ + MTL loader", ms[0].ntris() == 4 and ms[0].mat["color"][1] > 0.7)
    import struct as st
    tri = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    data = b"\0" * 80 + st.pack("<I", 2) + b"".join(np.zeros(3, np.float32).tobytes() + tri[i * 3:i * 3 + 3].tobytes() + b"\0\0" for i in range(2))
    (tmp / "two.stl").write_bytes(data)
    check("binary STL loader", three.load_prepared(three.prepare_model(tmp / "two.stl"))[0].ntris() == 2)
    if shutil.which("blender"):
        t = time.time()
        g = three.ensure_native_model(obj, force_glb=True)
        ms = three.load_gltf(g)
        check("Blender conversion (OBJ -> GLB)", sum(m.ntris() for m in ms) == 4, f"{time.time() - t:.1f}s")
    # text3d + transitions + camera tilt build and render
    p = tmp / "tr.json"
    p.write_text(json.dumps({"transition": "cube", "scenes": [
        {"dur": 1, "bg": "#ff0000"}, {"dur": 1, "bg": "#0000ff", "camera": {"ry": 10, "rx": 5}},
        {"dur": 1, "bg": "#00ff00", "transition": "flip-up",
         "layers": [{"type": "text3d", "text": "Hi", "size": 200, "ry": 20}]}]}))
    plan = build(p, quiet=True)
    ims = render_frames(plan, [1.0 + 0.35 / 2, 1.8, 2.1, 2.8], 0.25)  # first: halfway through the cube turn
    arrs = [np.asarray(i.toarray(colorType=skia.kRGBA_8888_ColorType)) for i in ims]
    mid = arrs[0][..., :3].reshape(-1, 3).astype(int)
    red = ((mid[:, 0] > 90) & (mid[:, 2] < 40)).mean()
    blue = ((mid[:, 2] > 90) & (mid[:, 0] < 40)).mean()
    check("cube transition shows both scenes", red > 0.15 and blue > 0.15, f"red {red:.2f} blue {blue:.2f}")
    corner = arrs[1][2, 2, :3]
    check("camera tilt keeps frame covered", corner[2] > 200, str(corner))
    check("text3d over flip transition", arrs[3][..., 1].mean() > 100 and (arrs[3][..., 0] > 200).any())
    # model lip-sync: talk_src swaps to the mouth-open model while that speaker talks; talk alone squash-bounces
    p = tmp / "talk3d.json"
    p.write_text(json.dumps({"cast": {"bob": {"voice": "am_michael"}}, "captions": False, "scenes": [{
        "say": [{"text": "Hello hello hello there my friend.", "speaker": "bob", "delay": 0.4}], "bg": "#000000",
        "layers": [{"type": "model", "src": str(tmp / "quad.glb"), "talk_src": str(obj), "talk": "bob", "size": 600,
                    "light": "flat", "x": 300},
                   {"type": "model", "model": "cube", "talk": True, "size": 300, "x": 800, "color": "#ffffff"}]}]}))
    plan = build(p, quiet=True)
    ts = [0.1] + [i / 30 for i in range(int(plan.words[0]["start"] * 30), int(plan.total * 30) - 12, 2)]
    envs = [plan.env_at("bob", t) for t in ts]
    loud = ts[1 + max(range(len(ts) - 1), key=lambda i: envs[i + 1])]
    a0, a1 = [np.asarray(i.toarray(colorType=skia.kRGBA_8888_ColorType)) for i in render_frames(plan, [0.1, loud], 0.5)]

    def green(a):
        q = a[:, :300, :3].reshape(-1, 3).astype(int)
        return ((q[:, 1] > 100) & (q[:, 0] < 90)).mean()

    def height(a):
        rows = np.nonzero((a[:, 330:, :3].max(axis=2) > 40).any(axis=1))[0]
        return rows.max() - rows.min() if len(rows) else 0
    check("model talk_src swaps while speaking", green(a0) < 0.001 < green(a1) and (a0[:, :300, 0] > 200).any(),
          f"green {green(a0):.4f} -> {green(a1):.4f} (env {max(envs):.2f})")
    check("model talk squash-bounces", height(a1) > height(a0), f"{height(a0)} -> {height(a1)} px")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="reel-test-"))
    try:
        section("parsing")
        check("parse_time m:ss", parse_time("1:02.5") == 62.5)
        check("parse_ranges", parse_ranges("0:03-0:10,12-") == [(3.0, 10.0), (12.0, None)])
        check("px percent", px("25%", 1080) == 270 and px(100, 1080) == 100)
        check("rgba hex/name", rgba("#ff000080") == (255, 0, 0, 128) and rgba("white") == (255, 255, 255, 255))
        words = [{"w": "Did", "start": 0.1, "end": 0.2}, {"w": "three", "start": 1.4, "end": 1.6},
                 {"w": "hearts?", "start": 1.6, "end": 2.0}, {"w": "three", "start": 3.0, "end": 3.2}]
        cue = Cue(10.0, 15.0, words)
        check("cue number", cue(2, None) == 12.0)
        check("cue @word", cue("@three", None) == 1.4)
        check("cue @word#2+0.1", abs(cue("@three#2+0.1", None) - 3.1) < 1e-9)
        check("cue @word:end punctuation", cue("@hearts:end", None) == 2.0)
        check("cue end-0.5", cue("end-0.5", None) == 14.5)
        check("cue chained offsets", abs(cue("@three+0.45+0.35", None) - 2.2) < 1e-9 and abs(cue("end-0.5-0.5", None) - 14.0) < 1e-9)
        try:
            cue("@banana", None)
            check("cue missing word errors", False)
        except ReelError:
            check("cue missing word errors", True)
        check("keyframes interp", abs(anim.keyframes([[0, 0], [1, 100, "linear"]], 0.25) - 25) < 1e-9)
        check("keyframes string step", anim.keyframes([[0, "happy"], [2, "sad"]], 1.0) == "happy"
              and anim.keyframes([[0, "happy"], [2, "sad"]], 2.5) == "sad")
        sq = {"type": "shape", "shape": "rect", "w": 400, "h": 400, "fill": "#ff0000"}
        f_none = _frame(tmp, [{**sq, "in": "none"}], t=0.0, name="in-none.json")
        f_pop = _frame(tmp, [{**sq, "in": "pop"}], t=0.0, name="in-pop.json")
        check("in: none is visible on its first frame", f_none[960, 540, 0] > 200 and f_pop[960, 540, 0] < 50,
              f"none {f_none[960, 540, 0]} pop {f_pop[960, 540, 0]}")

        section("text")
        L = Layout("hello world this wraps nicely 🐙", "Poppins Black", 80, width=500)
        check("layout wraps", len(L.lines) >= 2, f"{len(L.lines)} lines")
        check("emoji fallback run", any(f.is_emoji for w, *_ in L.placed for f, g, p in w.runs))
        L2 = Layout("W", "Montserrat 900", 100)
        L3 = Layout("W", "Montserrat 100", 100)
        check("variable font weight", L2.w > L3.w, f"{L2.w:.0f} vs {L3.w:.0f}")

        section("audio generators")
        t = time.time()
        for name in sfx.SFX:
            p = sfx.make(name)
            assert p.exists()
        check("all sfx generate", True, f"{len(sfx.SFX)} in {time.time() - t:.1f}s")
        for st in ("lofi", "hype", "epic"):
            p = music.generate(st, 8.0, seed=1)
            d = media_info(p)["duration"]
            lufs = measure_lufs(p)
            check(f"music {st}", 7.9 < d < 8.0 + 4.5 and abs(lufs + 16) < 1.5, f"{d:.1f}s {lufs:.1f} LUFS")

        section("templates (plan + preview frames)")
        for tpl in sorted((ROOT / "examples").glob("*.json")):
            if tpl.stem == "edit":
                continue
            dst = tmp / tpl.name
            shutil.copy(tpl, dst)
            plan = build(dst, quiet=True)
            ims = render_frames(plan, [plan.total * k / 5 for k in range(1, 5)], 0.25)
            check(f"template {tpl.stem}", plan.total > 3 and len(ims) == 4 and not plan.warnings,
                  f"{plan.total:.1f}s, {len(plan.words)} words" + (f", warnings: {plan.warnings}" if plan.warnings else ""))

        section("edit template with footage")
        shutil.copy(ROOT / "examples" / "edit.json", tmp / "edit.json")
        # build an 8 s footage clip (speech with pauses) from the test clip
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-stream_loop", "1", "-i", str(HERE / "small.mp4"),
                        "-t", "8", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(tmp / "footage.mp4")], check=True)
        plan = build(tmp / "edit.json", quiet=True)
        check("edit template plans", abs(plan.total - 5.5) < 0.05 and len(plan.words) > 0, f"{plan.total}s {len(plan.words)} words")

        section("multiple voices (cast, script shorthand, per-speaker captions)")
        test_voices(tmp)

        section("images (formats, animation, EXIF, outline, cutout)")
        test_images(tmp)

        section("3D (primitives, orientation, loaders, conversion)")
        test_3d(tmp)

        section("full render (coverage project, draft)")
        plan = build(HERE / "kitchen.yaml", quiet=True)
        out = tmp / "kitchen.mp4"
        t = time.time()
        render_video(plan, out, "draft")
        info = media_info(out)
        check("render duration", abs(info["duration"] - plan.total) < 0.15, f"{info['duration']:.2f} vs {plan.total:.2f}")
        check("render size draft", (info["width"], info["height"]) == (540, 960))
        check("render has audio", info["has_audio"])
        lufs = measure_lufs(out)
        check("loudness -14 LUFS", abs(lufs + 14) < 1.0, f"{lufs:.1f}")
        check("render speed", time.time() - t < 30, f"{time.time() - t:.1f}s")

        section("cli editing")
        reel = [sys.executable, "-m", "reel"]
        r = subprocess.run(reel + ["cut", str(HERE / "small.mp4"), "-o", str(tmp / "cut.mp4"), "--keep", "0-1,2-3"], capture_output=True, text=True)
        check("cut", r.returncode == 0 and abs(media_info(tmp / "cut.mp4")["duration"] - 2.0) < 0.1, r.stderr[-200:])
        r = subprocess.run(reel + ["jumpcut", str(tmp / "footage.mp4"), "-o", str(tmp / "jc.mp4")], capture_output=True, text=True)
        check("jumpcut", r.returncode == 0 and media_info(tmp / "jc.mp4")["duration"] < 8.0, r.stderr[-200:])
        r = subprocess.run(reel + ["transcribe", str(HERE / "small.mp4")], capture_output=True, text=True)
        check("transcribe", r.returncode == 0 and "@" in r.stdout, r.stdout[:80])
        r = subprocess.run(reel + ["voice", "Testing one two.", "-o", str(tmp / "v.mp3"), "--fx", "robot"], capture_output=True, text=True)
        check("voice + fx to mp3", r.returncode == 0 and media_info(tmp / "v.mp3")["duration"] > 0.5, r.stderr[-200:])
        bad = tmp / "bad.json"
        bad.write_text(json.dumps({"scenes": [{"layers": [{"type": "txt"}]}]}))
        r = subprocess.run(reel + ["plan", str(bad)], capture_output=True, text=True)
        check("bad layer type -> clear error", r.returncode == 2 and "Options:" in r.stderr)
        imp = tmp / "imported"
        srcs = [str(HERE / "anim.gif"), str(tmp / "img" / "rot6.jpg"), str(tmp / "img" / "tetra.obj")]
        if shutil.which("magick"):
            srcs.append(str(tmp / "img" / "photo.heic"))
        r = subprocess.run(reel + ["import", *srcs, "-d", str(imp), "--preview"], capture_output=True, text=True)
        ok = r.returncode == 0 and (imp / "anim.gif").exists() and (imp / "rot6.jpg").exists() and (imp / "import-preview.png").exists()
        if shutil.which("blender"):
            ok = ok and (imp / "tetra.glb").exists()
        if shutil.which("magick"):
            ok = ok and (imp / "photo.jpg").exists()
        check("import (gif, exif jpg, obj->glb, heic->jpg, preview)", ok, (r.stderr or r.stdout)[-200:])
        r = subprocess.run(reel + ["slideshow", str(HERE / "bg.jpg"), str(HERE / "anim.gif"), "-o", str(tmp / "slides.mp4"),
                                   "--dur", "1", "--draft"], capture_output=True, text=True)
        check("slideshow", r.returncode == 0 and abs(media_info(tmp / "slides.mp4")["duration"] - 2.0) < 0.15, r.stderr[-200:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{len(PASS)} passed, {len(FAIL)} failed" + (f": {FAIL}" if FAIL else ""))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
