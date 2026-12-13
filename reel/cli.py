"""`reel` command line."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

from .util import ROOT, ReelError, CACHE, log, media_info, parse_time

EXAMPLES = ROOT / "examples"


def _plan(path, quiet=False):
    from .plan import build
    return build(path, quiet=quiet)


def cmd_render(a):
    from .render import render_video
    t = time.time()
    plan = _plan(a.project)
    log(f"[reel] planned {plan.total:.2f}s in {time.time() - t:.1f}s")
    out = a.output or str(Path(a.project).with_suffix(".mp4") if not a.draft else Path(a.project).with_suffix(".draft.mp4"))
    quality = "draft" if a.draft else ("high" if a.high else "final")
    render_video(plan, out, quality, a.workers, a.gpu, parse_time(a.t_from), parse_time(a.t_to))
    if a.srt is not None:
        from .plan import write_srt
        srt = a.srt or str(Path(out).with_suffix(".srt"))
        write_srt(plan, srt)
        log(f"[reel] subtitles: {srt}")
    print(out)


def cmd_preview(a):
    from .render import contact_sheet, render_frames
    plan = _plan(a.project)
    if a.at:
        times = [parse_time(x) for x in a.at.split(",") if x.strip()]
    else:
        n = a.n
        times = [plan.total * (i + 0.5) / n for i in range(n)]
    out = a.output or str(Path(a.project).with_suffix(".preview.png"))
    from .render import safe_overlay
    if a.full and len(times) == 1:
        ims = render_frames(plan, times, 1.0)
        if a.safe:
            ims = [safe_overlay(i) for i in ims]
        import skia
        ims[0].save(out, skia.kPNG)
    else:
        ims = render_frames(plan, times, 0.5 if not a.full else 1.0)
        if a.safe:
            ims = [safe_overlay(i) for i in ims]
        contact_sheet(ims, [f"{t:.2f}s" for t in times], out, a.cols)
    print(out)


def cmd_plan(a):
    from .plan import summary, write_srt
    plan = _plan(a.project)
    if a.srt:
        print(write_srt(plan, a.srt))
        return
    if a.json:
        print(json.dumps({"duration": plan.total, "scenes": [{k: s[k] for k in ("idx", "start", "end", "dur")} for s in plan.scenes],
                          "words": plan.words, "chunks": [{k: c[k] for k in ("start", "end", "text")} for c in plan.chunks]}, indent=1))
    else:
        print(summary(plan))


def cmd_new(a):
    if a.list or not a.project:
        for p in sorted(EXAMPLES.glob("*.json")):
            print(f"  {p.stem:10s} {json.loads(p.read_text()).get('title', '')}")
        return
    src = EXAMPLES / f"{a.template}.json"
    if not src.exists():
        raise ReelError(f"no template {a.template!r}. Options: {', '.join(p.stem for p in sorted(EXAMPLES.glob('*.json')))}")
    dst = Path(a.project)
    if dst.exists() and not a.force:
        raise ReelError(f"{dst} exists (use --force)")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, dst)
    print(dst)


def cmd_voice(a):
    from .voice import speak_cli
    text = a.text if a.text != "-" else sys.stdin.read()
    out = speak_cli(text, a.voice, a.speed, a.fx, a.output, a.lang)
    print(f"{out}  ({media_info(out)['duration']:.2f}s)")


def cmd_voices(a):
    from .voice import FX, VOICE_NOTES, list_voices
    vs = list_voices()
    print("English voices:")
    for v in vs:
        if v in VOICE_NOTES:
            print(f"  {v:12s} {VOICE_NOTES[v]}")
    other = [v for v in vs if v not in VOICE_NOTES]
    print("Other languages (prefix e=es f=fr h=hi i=it j=ja p=pt-br z=zh):\n  " + " ".join(other))
    print("Blend voices: 'af_heart:60,am_adam:40'.  Effects (fx): " + ", ".join(FX) + ", pitch:<x>, af:<ffmpeg filter>")


def cmd_music(a):
    from . import music
    if a.list:
        for k, v in music.STYLES.items():
            print(f"  {k:9s} {v['bpm']:>3} bpm  {v['desc']}")
        return
    p = music.generate(a.style, a.dur, a.seed, a.bpm, a.key, None, fit=True)
    if a.output:
        shutil.copy(p, a.output)
        p = a.output
    print(f"{p}  ({media_info(p)['duration']:.2f}s)")


def cmd_sfx(a):
    from . import sfx
    if a.list or not a.name:
        for k, v in sfx.SFX_NOTES.items():
            print(f"  {k:10s} {v}")
        return
    p = sfx.make(a.name, a.pitch, a.dur, a.seed)
    if a.output:
        shutil.copy(p, a.output)
        p = a.output
    print(p)


def cmd_cut(a):
    from .edit import cut
    print(cut(a.input, a.output, a.keep, a.remove, a.copy))


def cmd_jumpcut(a):
    from .edit import jumpcut
    print(jumpcut(a.input, a.output, a.thresh, a.min, a.pad))


def _quick_project(inputs, fit, transition, captions, music_style, image_dur=3.0, zoom=1.12):
    from .images import IMAGE_EXTS, is_url
    scenes = []
    for p in inputs:
        low = str(p).lower().split("?")[0]
        if is_url(p) or any(low.endswith(e) for e in IMAGE_EXTS):
            src = p if is_url(p) else str(Path(p).resolve())
            k = len(scenes)  # alternate Ken Burns direction per photo
            z = [1.0, zoom] if k % 2 == 0 else [zoom, 1.0]
            scenes.append({"bg": {"image": src, "fit": fit if fit != "stretch" else "cover", "zoom": z}, "dur": image_dur})
        else:
            scenes.append({"video": {"src": str(Path(p).resolve()), "fit": fit, "volume": 1.0, "transcribe": bool(captions)}})
    proj = {"scenes": scenes, "transition": transition or "none", "captions": captions or False}
    if music_style:
        has_video = any("video" in sc for sc in scenes)
        proj["music"] = {"style": music_style, "volume": 0.15 if has_video else 0.6}
    return proj


def cmd_vertical(a):
    _run_quick(a, [a.input])


def cmd_concat(a):
    _run_quick(a, a.inputs)


def cmd_slideshow(a):
    from .images import expand_sources
    srcs = expand_sources(a.inputs)
    if not srcs:
        raise ReelError("no images found")
    _run_quick(a, srcs)


def _run_quick(a, inputs):
    import tempfile
    from .plan import build
    from .render import render_video
    proj = _quick_project(inputs, a.fit, getattr(a, "transition", None), getattr(a, "captions", None), a.music,
                          getattr(a, "dur", 3.0) or 3.0, getattr(a, "zoom", 1.12))
    with tempfile.TemporaryDirectory() as d:
        pj = Path(d) / "quick.json"
        pj.write_text(json.dumps(proj))
        plan = build(pj)
        render_video(plan, a.output, "draft" if a.draft else "final", None, a.gpu)
    print(a.output)


def cmd_import(a):
    from .images import MODEL_EXTS, expand_sources, import_one, is_url
    dest = Path(a.dir).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    taken: set = set()
    srcs = expand_sources(a.sources)
    if not srcs:
        raise ReelError("nothing to import (give files, folders, globs or URLs)")
    done = []
    for i, src in enumerate(srcs):
        name = a.name if a.name and len(srcs) == 1 else (f"{a.name}-{i + 1}" if a.name else None)
        info = import_one(src, dest, a.cutout, a.outline, a.max, name, taken)
        done.append(info)
        rel = os.path.relpath(info["path"], Path.cwd())
        if rel.startswith(".."):
            rel = str(info["path"])
        if info["kind"] == "model":
            d = info["dims"]
            print(f"{rel}  3D model: {info['meshes']} meshes, {info['triangles']:,} triangles, "
                  f"{info['textures']} textured, size {d[0]} x {d[1]} x {d[2]}")
            print(f'   {{"type": "model", "src": "{rel}", "size": 600}}   (add "up": "z" if it lies on its back)')
        else:
            extra = f", {info['frames']} frames / {info['duration']}s" if info["frames"] > 1 else ""
            print(f"{rel}  {info['w']}x{info['h']}{' alpha' if info['alpha'] else ''}{extra}")
            w = 600 if info["w"] >= info["h"] else 420
            print(f'   {{"type": "image", "src": "{rel}", "w": {w}}}')
    if a.preview:
        out = _import_preview(done, dest)
        print(f"preview: {out}")


def _import_preview(items, dest):
    """One PNG showing every imported asset (models from 4 sides) so you can check orientation/cutouts."""
    import tempfile
    from .plan import build
    from .render import render_frames
    n = len(items)
    cols = 2 if n > 1 else 1
    rows = (n + cols - 1) // cols
    cw, ch = 1080 // cols, max(480, 1920 // max(rows, 1))
    layers = []
    for i, it in enumerate(items):
        cx, cy = (i % cols) * cw + cw / 2, (i // cols) * ch + ch / 2
        if it["kind"] == "model":
            s = min(cw, ch) * 0.42
            for k, ry in enumerate((0, 90, 180, 270)):
                layers.append({"type": "model", "src": str(it["path"]), "size": s, "ry": ry, "rx": 10,
                               "x": cx + (k % 2 - 0.5) * cw * 0.5, "y": cy + (k // 2 - 0.5) * ch * 0.48})
        else:
            k = min(cw * 0.9 / it["w"], ch * 0.8 / it["h"])
            layers.append({"type": "image", "src": str(it["path"]), "w": it["w"] * k, "x": cx, "y": cy})
        layers.append({"type": "text", "text": Path(it["path"]).name, "size": 30, "x": cx, "y": (i // cols) * ch + 24,
                       "font": "Poppins SemiBold"})
    proj = {"duration": 1, "bg": {"pattern": "checker", "colors": ["#2a2a33", "#33333d"], "speed": 0}, "layers": layers}
    with tempfile.TemporaryDirectory() as d:
        pj = Path(d) / "preview.json"
        pj.write_text(json.dumps(proj))
        plan = build(pj, quiet=True)
        im = render_frames(plan, [0.5], 0.75)[0]
    out = dest / "import-preview.png"
    import skia
    im.save(str(out), skia.kPNG)
    return out


def cmd_transcribe(a):
    from .edit import transcribe
    words = transcribe(a.input, a.output, a.srt)
    if not a.output:
        print(" ".join(f"{w['w']}@{w['start']:.2f}" for w in words))
    else:
        print(a.output)


def cmd_sheet(a):
    from .edit import video_sheet
    out = a.output or str(Path(a.input).with_suffix(".sheet.png"))
    print(video_sheet(a.input, out, a.n, a.cols))


def cmd_probe(a):
    info = media_info(a.input)
    print(json.dumps(info, indent=1))


def cmd_fonts(a):
    from .text import list_fonts
    for fam, weights in list_fonts().items():
        print(f"  {fam:18s} {', '.join(weights)}")
    print("Any installed system font also works by family name (e.g. 'Noto Sans Bold', 'DejaVu Serif').")
    print("Spec format: 'Family Weight' e.g. 'Poppins Black', 'Montserrat 800', or a .ttf path.")


def cmd_docs(a):
    print((ROOT / "REFERENCE.md").read_text())


def cmd_doctor(a):
    import subprocess
    ok = True
    for tool in ("ffmpeg", "ffprobe", "fluidsynth", "fc-match"):
        p = shutil.which(tool)
        print(f"  {'ok ' if p else 'MISSING'} {tool} {p or ''}")
        ok &= bool(p)
    from .voice import model_paths
    m, v = model_paths()
    print(f"  ok  kokoro {m}")
    from .music import soundfont
    print(f"  ok  soundfont {soundfont()}")
    wh = ROOT / "models" / "whisper"
    print(f"  {'ok ' if wh.exists() else 'MISSING (downloads on first use)'} whisper {wh}")
    from .render import gpu_device
    print(f"  gpu device for --gpu: {gpu_device()}")
    try:
        from .three import gl_info
        print(f"  ok  3D layers (OpenGL/EGL): {gl_info()}")
    except Exception as e:
        print(f"  MISSING 3D layers: {e}")
    for tool, why in (("blender", "3D formats other than glb/gltf/obj/stl"), ("magick", "HEIC/AVIF/PSD/JXL images")):
        p = shutil.which(tool)
        print(f"  {'ok ' if p else 'optional, missing'} {tool} ({why}) {p or ''}")
    cut = ROOT / "models" / "cutout" / "isnet-general-use.onnx"
    print(f"  {'ok ' if cut.exists() else 'downloads on first use'} cutout model {cut}")
    print(f"  cache: {CACHE}")
    print("all good" if ok else "some tools missing")


def cmd_clean(a):
    if CACHE.exists():
        size = sum(f.stat().st_size for f in CACHE.rglob("*") if f.is_file())
        shutil.rmtree(CACHE)
        print(f"removed {CACHE} ({size / 1e6:.1f} MB)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="reel", description="YouTube Shorts toolkit: AI voices, 2D animation, music, SFX, captions, editing. "
                                 "Projects are JSON files (see `reel docs`).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("render", help="render a project to mp4")
    p.add_argument("project")
    p.add_argument("-o", "--output")
    p.add_argument("--draft", action="store_true", help="half resolution, fastest encode")
    p.add_argument("--high", action="store_true", help="slower x264 preset, smaller file")
    p.add_argument("--gpu", action="store_true", help="encode with VAAPI (AMD GPU)")
    p.add_argument("--workers", type=int)
    p.add_argument("--from", dest="t_from")
    p.add_argument("--to", dest="t_to")
    p.add_argument("--srt", nargs="?", const="", help="also write subtitles (.srt next to the video, or this path)")
    p.set_defaults(fn=cmd_render)

    p = sub.add_parser("preview", help="render frames to a contact sheet PNG (look at it!)")
    p.add_argument("project")
    p.add_argument("--at", help="comma-separated times, e.g. 0.5,2,4.2")
    p.add_argument("-n", type=int, default=8, help="evenly spaced frames when --at not given")
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--full", action="store_true", help="full resolution (single --at gives a plain PNG)")
    p.add_argument("--safe", action="store_true", help="tint areas covered by the Shorts player UI")
    p.add_argument("-o", "--output")
    p.set_defaults(fn=cmd_preview)

    p = sub.add_parser("plan", help="print resolved timeline: scenes, word timings, sfx")
    p.add_argument("project")
    p.add_argument("--json", action="store_true")
    p.add_argument("--srt", help="write subtitles to this .srt path")
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("new", help="create a project from a template (--list shows templates)")
    p.add_argument("project", nargs="?")
    p.add_argument("--list", action="store_true")
    p.add_argument("-t", "--template", default="facts")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_new)

    p = sub.add_parser("voice", help="text to speech wav/mp3")
    p.add_argument("text", help="text, or - for stdin")
    p.add_argument("-v", "--voice", default="af_heart")
    p.add_argument("-s", "--speed", type=float, default=1.0)
    p.add_argument("--fx")
    p.add_argument("--lang")
    p.add_argument("-o", "--output", default="voice.wav")
    p.set_defaults(fn=cmd_voice)

    p = sub.add_parser("voices", help="list voices and voice effects")
    p.set_defaults(fn=cmd_voices)

    p = sub.add_parser("music", help="generate background music")
    p.add_argument("--style", default="lofi")
    p.add_argument("-d", "--dur", type=float, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bpm", type=float)
    p.add_argument("--key")
    p.add_argument("-o", "--output")
    p.add_argument("--list", action="store_true")
    p.set_defaults(fn=cmd_music)

    p = sub.add_parser("sfx", help="generate a sound effect (no name = list)")
    p.add_argument("name", nargs="?")
    p.add_argument("--pitch", type=float, default=1.0)
    p.add_argument("--dur", type=float)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("-o", "--output")
    p.add_argument("--list", action="store_true")
    p.set_defaults(fn=cmd_sfx)

    p = sub.add_parser("cut", help="keep/remove time ranges of a video (frame-accurate)")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--keep", help="e.g. 0:03-0:10,12-15.5")
    p.add_argument("--remove", help="e.g. 4-6.5,20-")
    p.add_argument("--copy", action="store_true", help="stream copy one range (instant, keyframe-accurate)")
    p.set_defaults(fn=cmd_cut)

    p = sub.add_parser("jumpcut", help="remove silences (talking-head jump cuts)")
    p.add_argument("input")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--thresh", type=float, default=-35.0, help="silence threshold dB")
    p.add_argument("--min", type=float, default=0.4, help="min silence length s")
    p.add_argument("--pad", type=float, default=0.08, help="keep this much around speech")
    p.set_defaults(fn=cmd_jumpcut)

    for name, fn, helptxt in (("vertical", cmd_vertical, "convert any video to 1080x1920 (blur/cover/contain)"),
                              ("concat", cmd_concat, "join videos and images into one vertical short")):
        p = sub.add_parser(name, help=helptxt)
        if name == "vertical":
            p.add_argument("input")
        else:
            p.add_argument("inputs", nargs="+")
            p.add_argument("--transition", default="none")
        p.add_argument("-o", "--output", required=True)
        p.add_argument("--fit", default="blur", choices=["blur", "cover", "contain", "stretch"])
        p.add_argument("--captions", nargs="?", const="bold", help="auto captions from speech (style)")
        p.add_argument("--dur", type=float, default=3.0, help="seconds per image input")
        p.add_argument("--music", help="add generated music of this style")
        p.add_argument("--draft", action="store_true")
        p.add_argument("--gpu", action="store_true")
        p.set_defaults(fn=fn)

    p = sub.add_parser("slideshow", help="photos/GIFs (files, folders, globs, URLs) -> vertical slideshow with Ken Burns")
    p.add_argument("inputs", nargs="+")
    p.add_argument("-o", "--output", required=True)
    p.add_argument("--dur", type=float, default=3.0, help="seconds per image")
    p.add_argument("--transition", default="fade")
    p.add_argument("--fit", default="blur", choices=["blur", "cover", "contain"])
    p.add_argument("--zoom", type=float, default=1.12, help="Ken Burns zoom amount (1 = none)")
    p.add_argument("--music", help="add generated music of this style")
    p.add_argument("--draft", action="store_true")
    p.add_argument("--gpu", action="store_true")
    p.set_defaults(fn=cmd_slideshow)

    p = sub.add_parser("import", help="bring images / GIFs / 3D models (files, folders, globs, URLs) into a folder, "
                                      "converting HEIC/AVIF/PSD/FBX..., optional background removal")
    p.add_argument("sources", nargs="+")
    p.add_argument("-d", "--dir", default=".", help="destination folder (default: current)")
    p.add_argument("--cutout", action="store_true", help="remove the background (local AI model, ~1-2 s/image)")
    p.add_argument("--outline", type=float, help="add a white sticker outline of this many px")
    p.add_argument("--max", type=int, default=2160, help="downscale images larger than this (px, longest side)")
    p.add_argument("--name", help="output file name (without extension)")
    p.add_argument("--preview", action="store_true", help="also write import-preview.png showing everything imported")
    p.set_defaults(fn=cmd_import)

    p = sub.add_parser("transcribe", help="word timestamps (json) and/or .srt from speech")
    p.add_argument("input")
    p.add_argument("-o", "--output")
    p.add_argument("--srt")
    p.set_defaults(fn=cmd_transcribe)

    p = sub.add_parser("sheet", help="contact sheet of an existing video (to inspect output)")
    p.add_argument("input")
    p.add_argument("-n", type=int, default=12)
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("-o", "--output")
    p.set_defaults(fn=cmd_sheet)

    p = sub.add_parser("probe", help="media info")
    p.add_argument("input")
    p.set_defaults(fn=cmd_probe)

    sub.add_parser("fonts", help="list bundled fonts").set_defaults(fn=cmd_fonts)
    sub.add_parser("docs", help="print the full project-format reference").set_defaults(fn=cmd_docs)
    sub.add_parser("doctor", help="check dependencies").set_defaults(fn=cmd_doctor)
    sub.add_parser("clean-cache", help="delete cached voices/music/sfx").set_defaults(fn=cmd_clean)

    a = ap.parse_args(argv)
    try:
        a.fn(a)
    except ReelError as e:
        print(f"reel: error: {e}", file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
