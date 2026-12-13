"""Load a project file and resolve it into an absolute timeline (the Plan)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import align, anim, music, sfx, voice
from .util import ReelError, log, media_info, parse_time, px, resolve_path

LAYER_TYPES = ["text", "emoji", "image", "video", "shape", "character", "particles", "progress", "counter", "model",
               "text3d"]
COMMON_KEYS = {"type", "start", "end", "dur", "x", "y", "anchor", "scale", "sx", "sy", "rot", "opacity",
               "in", "out", "loop", "anim", "shadow", "blend", "id", "comment", "blur", "z", "until", "flip",
               "rx", "ry", "perspective"}
TEXT_STYLE = {"text", "font", "size", "color", "stroke", "stroke_color", "align", "width", "line_height", "tracking",
              "upper", "box", "box_pad", "box_radius", "highlight", "highlight_color", "glow", "gradient", "angle"}
MODEL_KEYS = {"model", "src", "image", "video", "emoji", "text", "size", "w", "h", "depth", "bevel", "color", "tint",
              "side_color", "side_shade", "metal", "rough", "shading", "rz", "spin", "fov", "up", "wireframe",
              "outline", "outline_color", "light", "light_power", "ambient", "rim", "glow", "dims", "tube", "crop",
              "speed", "trim", "video_loop", "cutout", "talk", "talk_src", "speaker"}
TYPE_KEYS = {
    "text": {"text", "font", "size", "color", "stroke", "stroke_color", "align", "width", "line_height",
             "tracking", "upper", "box", "box_pad", "box_radius", "highlight", "highlight_color", "glow", "gradient",
             "angle"},
    "counter": {"from", "to", "decimals", "round", "prefix", "suffix", "commas", "font", "size", "color", "stroke",
                "stroke_color", "count_dur", "ease", "box", "box_pad", "box_radius", "upper", "glow"},
    "emoji": {"char", "size"},
    "image": {"src", "w", "h", "fit", "radius", "border", "border_color", "talk", "talk_src", "speaker", "crop",
              "cutout", "outline", "outline_color", "speed", "play"},
    "model": MODEL_KEYS | TEXT_STYLE,
    "text3d": MODEL_KEYS | TEXT_STYLE,
    "video": {"src", "trim", "w", "h", "fit", "radius", "border", "border_color", "volume", "speed", "loop", "mute"},
    "shape": {"shape", "w", "h", "r", "radius", "fill", "stroke", "stroke_width", "points", "sides", "inner",
              "head", "dash", "cap", "gradient", "angle", "closed"},
    "character": {"style", "color", "size", "name", "talk", "mood", "look", "blink", "arms", "feet", "glasses",
                  "hat", "hat_color", "cheeks", "wave", "outline", "eye_color", "seed"},
    "particles": {"mode", "count", "colors", "emoji", "size", "speed", "spread", "gravity", "seed", "area", "life", "char"},
    "progress": {"color", "bg", "height", "pos", "radius"},
}
# per-speaker caption overrides (cast.<name>.caption) and the auto palette for `captions.speakers`
SPEAKER_CAPTION_KEYS = {"font", "size", "color", "highlight", "stroke", "stroke_color", "upper", "word_space", "x", "y",
                        "width", "label", "tag_color"}
SPEAKER_PALETTE = ["#FFE600", "#4FD1FF", "#FF5C8A", "#7CFF6B", "#C38BFF", "#FF9F43"]
CAPTION_KEYS = {"speakers", "tags",
                "style", "font", "size", "color", "highlight", "stroke", "stroke_color", "words", "chars",
                "upper", "width", "word_space", "x", "y"}
TRANSITIONS = ["none", "cut", "fade", "slide-left", "slide-right", "slide-up", "slide-down", "zoom", "wipe",
               "circle", "whip", "flash", "push-left", "push-up", "cube", "cube-up", "flip", "flip-up"]
CAPTION_STYLES = {
    "bold": dict(font="Poppins Black", size=86, color="#ffffff", highlight="#FFE600", stroke=12,
                 stroke_color="#000000", words=3, chars=20, upper=True, y="70%", word_space=1.5),
    "box": dict(font="Poppins ExtraBold", size=80, color="#ffffff", highlight="#7C3AED", stroke=10,
                stroke_color="#000000", words=3, chars=20, upper=True, y="70%", word_space=1.6),
    "karaoke": dict(font="Montserrat 900", size=78, color="#ffffff", highlight="#22d3ee", stroke=10,
                    stroke_color="#000000", words=5, chars=28, upper=False, y="72%"),
    "minimal": dict(font="Poppins SemiBold", size=64, color="#ffffff", highlight=None, stroke=0,
                    stroke_color="#000000", words=7, chars=38, upper=False, y="78%"),
    "single": dict(font="Anton", size=150, color="#ffffff", highlight="#ffffff", stroke=14,
                   stroke_color="#000000", words=1, chars=30, upper=True, y="62%"),
    "pop": dict(font="Luckiest Guy", size=96, color="#ffffff", highlight="#FF4D4D", stroke=12,
                stroke_color="#000000", words=2, chars=16, upper=True, y="68%", word_space=2.2),
}


class Plan:
    """Picklable resolved project."""

    def __init__(self):
        self.W = 1080
        self.H = 1920
        self.fps = 30
        self.total = 0.0
        self.scenes = []
        self.layers = []
        self.words = []
        self.captions = None
        self.chunks = []
        self.audio = []
        self.music = None
        self.env = {}
        self.base = Path(".")
        self.bg = "#101014"
        self.warnings = []

    def env_at(self, who, t):
        arr = self.env.get(who)
        if arr is None:
            return 0.0
        i = int(round(t * self.fps))
        return float(arr[i]) if 0 <= i < len(arr) else 0.0


def load_file(path: Path) -> dict:
    txt = Path(path).read_text()
    if path.suffix.lower() in (".yml", ".yaml"):
        import yaml
        return yaml.safe_load(txt) or {}
    try:
        return json.loads(txt)
    except json.JSONDecodeError as e:
        raise ReelError(f"{path}: invalid JSON at line {e.lineno} col {e.colno}: {e.msg}")


def _norm_voice(v):
    if v is None:
        return {}
    if isinstance(v, str):
        return {"voice": v}
    return dict(v)


def _script(text, speaker, cast):
    """Script shorthand: "bob: Hi!\namy: Hey." -> one line per cast speaker. Only names defined in `cast` split a
    line, so ordinary colons ("Population: one.") stay text; unprefixed lines continue the previous speaker."""
    names = {n.lower(): n for n in cast}
    if not names or ":" not in text:
        return [{"text": text, "speaker": speaker}]
    out = []
    for raw in text.splitlines():
        m = re.match(r"\s*([^\s:][^:]{0,40}?)\s*:\s*(.*)$", raw)
        if m and m.group(1).lower() in names:
            out.append({"text": m.group(2).strip(), "speaker": names[m.group(1).lower()]})
        elif raw.strip():
            if out:
                out[-1]["text"] = (out[-1]["text"] + " " + raw.strip()).strip()
            else:
                out.append({"text": raw.strip(), "speaker": speaker})
    out = [ln for ln in out if ln["text"]]
    return out if any(ln["speaker"] != speaker for ln in out) else [{"text": text, "speaker": speaker}]


def _lines(say, speaker, cast=None):
    cast = cast or {}
    if say is None:
        return []
    if isinstance(say, str):
        return _script(say, speaker, cast)
    out = []
    for it in say:
        if isinstance(it, str):
            out.extend(_script(it, speaker, cast))
        else:
            d = dict(it)
            d.setdefault("speaker", speaker)
            if "text" not in d:
                raise ReelError(f"voice line needs 'text': {it}")
            out.append(d)
    return out


class Cue:
    """Resolve time specs: 2.5 | '@word' | '@word#2+0.1' | '@word:end' | 'w3' | 'end-0.5'."""

    def __init__(self, t0, t1, words):
        self.t0, self.t1, self.words = t0, t1, words

    def __call__(self, v, default):
        if v is None:
            return default
        if isinstance(v, (int, float)):
            return self.t0 + float(v)
        s = str(v).strip()
        off = 0.0
        while True:  # trailing offsets, chainable: "@word+0.45+0.35" = "@word+0.8"
            m = re.match(r"^(.*?)([+-]\s*\d+(?:\.\d+)?)$", s)
            if not (m and m.group(1) and not re.match(r"^[\d:.]+$", s)):
                break
            s, off = m.group(1).strip(), off + float(m.group(2).replace(" ", ""))
        if s.startswith("@"):
            tgt = s[1:]
            use_end = tgt.endswith(":end")
            if use_end:
                tgt = tgt[:-4]
            occ = 1
            if "#" in tgt:
                tgt, n = tgt.rsplit("#", 1)
                occ = int(n)
            key = align.norm(tgt)
            hits = [w for w in self.words if align.norm(w["w"]) == key]
            if not hits:
                hits = [w for w in self.words if align.norm(w["w"]).startswith(key)] if key else []
            if len(hits) < occ:
                spoken = " ".join(w["w"] for w in self.words[:40])
                raise ReelError(f"word cue {v!r}: word not spoken here. Spoken: {spoken[:300]}")
            w = hits[occ - 1]
            return (w["end"] if use_end else w["start"]) + off
        if re.match(r"^w\d+$", s):
            i = int(s[1:])
            if i >= len(self.words):
                raise ReelError(f"word cue {v!r}: only {len(self.words)} words here")
            return self.words[i]["start"] + off
        if s == "end":
            return self.t1 + off
        if s == "start":
            return self.t0 + off
        return self.t0 + parse_time(s, "time") + off


def _check_keys(spec, where, warnings):
    t = spec.get("type")
    allowed = COMMON_KEYS | TYPE_KEYS.get(t, set())
    for k in spec:
        if k not in allowed and not k.startswith("_"):
            warnings.append(f"{where}: unknown key {k!r} for {t} layer (ignored)")


def _prep_layer(spec, cue: Cue, t_default_end, plan: Plan, where, scene_idx):
    if not isinstance(spec, dict) or "type" not in spec:
        raise ReelError(f"{where}: each layer needs a 'type' ({', '.join(LAYER_TYPES)})")
    if spec["type"] not in LAYER_TYPES:
        raise ReelError(f"{where}: unknown layer type {spec['type']!r}. Options: {', '.join(LAYER_TYPES)}")
    _check_keys(spec, where, plan.warnings)
    L = dict(spec)
    t0 = cue(spec.get("start"), cue.t0)
    if spec.get("dur") is not None:
        t1 = t0 + parse_time(spec["dur"])
    elif spec.get("end") is not None or spec.get("until") is not None:
        t1 = cue(spec.get("end", spec.get("until")), t_default_end)
    else:
        t1 = t_default_end
    if t1 <= t0:
        t1 = t0 + 0.05
    L["_t0"], L["_t1"], L["_scene"] = t0, t1, scene_idx

    def kf_times(v):
        # keyframe times: numbers are seconds from layer start; strings may be cues like "@word" or "end-0.5"
        if isinstance(v, list) and v and all(isinstance(k, (list, tuple)) and len(k) >= 2 for k in v) \
                and any(isinstance(k[0], str) for k in v):
            out = []
            for k in v:
                tt = k[0]
                if isinstance(tt, str):
                    tt = round(cue(tt, t0) - t0, 4)
                out.append([tt] + list(k[1:]))
            return out
        return v

    from .draw import ANIMATABLE
    for k in list(L):
        if k in ANIMATABLE:
            L[k] = kf_times(L[k])
    if isinstance(L.get("anim"), dict):
        L["anim"] = {k: kf_times(v) for k, v in L["anim"].items()}
    L["_in"] = anim.norm_effect(spec.get("in"))
    L["_out"] = anim.norm_effect(spec.get("out"), 0.3)
    for k in ("_in", "_out"):
        if L[k] and L[k]["type"] not in anim.IN_PRESETS:
            raise ReelError(f"{where}: unknown animation {L[k]['type']!r}. Options: {', '.join(anim.IN_PRESETS)}")
    L["_loops"] = anim.norm_loops(spec.get("loop"))
    _prep_media(L, spec, plan, where)
    if L["type"] == "video":
        info = media_info(L["src"])
        L["_info"] = info
        vol = float(spec.get("volume", 0) or 0)
        if vol > 0 and info["has_audio"] and not spec.get("mute"):
            trim = spec.get("trim") or [0, None]
            a0 = parse_time(trim[0]) or 0.0
            a1 = parse_time(trim[1]) if len(trim) > 1 and trim[1] is not None else info["duration"]
            spd = float(spec.get("speed", 1.0))
            plan.audio.append({"path": L["src"], "at": t0, "start": a0, "dur": min(a1 - a0, (t1 - t0) * spd),
                               "volume": vol, "speed": spd, "kind": "video"})
    if L["type"] == "text" and L["_in"] and L["_in"]["type"] in ("type", "words", "speech"):
        n = len(str(spec.get("text", "")))
        L["_auto_in_dur"] = max(0.3, min(3.0, n * 0.045))
    if L["_in"] and L["_in"]["type"] == "speech":
        # map text words onto spoken words for per-word reveal
        sw = [w for w in plan.words if (scene_idx is None or w["scene"] == scene_idx) and w["start"] >= t0 - 0.05]
        times, j = [], 0
        for tw in str(spec.get("text", "")).split():
            k = align.norm(tw)
            found = None
            for jj in range(j, len(sw)):
                if align.norm(sw[jj]["w"]) == k:
                    found = jj
                    break
            if found is not None:
                times.append(sw[found]["start"] - t0)
                j = found + 1
            else:
                times.append(times[-1] if times else 0.0)
        L["_word_times"] = times
    return L


def _prep_media(L, spec, plan, where):
    """Resolve every file a layer reads: URLs are downloaded, HEIC/AVIF/TIFF/PSD converted, `cutout` applied,
    3D models parsed (or converted with Blender) once here so render workers just load cached files."""
    from . import images
    t = L["type"]
    try:
        if t == "image":
            for k in ("src", "talk_src"):
                if spec.get(k):
                    L[k] = images.prepare(spec[k], plan.base)
                    if spec.get("cutout"):
                        L[k] = str(images.cutout(L[k]))
            if not spec.get("src"):
                raise ReelError("image layer needs `src` (file path or URL)")
        elif t == "video":
            if spec.get("src"):
                p = resolve_path(spec["src"], plan.base)
                if not p.exists():
                    raise ReelError(f"file not found: {p}")
                L["src"] = str(p)
        elif t in ("model", "text3d"):
            if spec.get("src"):
                from .three import prepare_model
                L["_model"] = prepare_model(spec["src"], plan.base)
            if spec.get("talk_src"):
                if not spec.get("src"):
                    raise ReelError("`talk_src` on a model layer needs `src` (the mouth-closed model)")
                from .three import prepare_model
                L["_model_talk"] = prepare_model(spec["talk_src"], plan.base)
            if spec.get("image"):
                L["image"] = images.prepare(spec["image"], plan.base)
                if spec.get("cutout"):
                    L["image"] = str(images.cutout(L["image"]))
            if spec.get("video"):
                p = resolve_path(spec["video"], plan.base)
                if not p.exists():
                    raise ReelError(f"file not found: {p}")
                L["video"] = str(p)
                L["_vinfo"] = media_info(p)
            if t == "text3d" and spec.get("text") is None:
                raise ReelError("text3d layer needs `text`")
            from . import three
            if t == "model" and not any(spec.get(k) for k in ("model", "src", "image", "video", "emoji", "text")):
                raise ReelError("model layer needs `model` (cube, sphere, ...), `src` (a 3D file), `image`, `video`, "
                                "`emoji` or `text`")
            if spec.get("model") and spec["model"] not in three.PRIMITIVES:
                raise ReelError(f"unknown 3D model {spec['model']!r}. Built-in: {', '.join(three.PRIMITIVES)} "
                                "(or `src` a .glb/.obj/.stl/.fbx file)")
            for key, opts in (("shading", three.SHADING), ("up", three.UP_FIX)):
                if spec.get(key) is not None and str(spec[key]).lower() not in opts:
                    raise ReelError(f"{key} {spec[key]!r} unknown. Options: {', '.join(opts)}")
            if isinstance(spec.get("light"), str) and spec["light"] not in three.LIGHTS:
                raise ReelError(f"light {spec['light']!r} unknown. Options: {', '.join(three.LIGHTS)} or [x, y, z]")
    except ReelError as e:
        raise ReelError(f"{where}: {e}")


def _prep_bg(bg, plan, where):
    if isinstance(bg, dict) and bg.get("image"):
        from . import images
        bg = dict(bg)
        try:
            bg["image"] = images.prepare(bg["image"], plan.base)
        except ReelError as e:
            raise ReelError(f"{where}: {e}")
    return bg


def _scene_bg(sc, raw):
    return sc.get("bg", raw.get("bg", "#101014"))


def build(path, draft=False, quiet=False) -> Plan:
    path = Path(path).resolve()
    raw = load_file(path)
    plan = Plan()
    plan.base = path.parent
    size = raw.get("size", [1080, 1920])
    plan.W, plan.H = int(size[0]), int(size[1])
    plan.fps = int(raw.get("fps", 30))
    plan.bg = _prep_bg(raw.get("bg", "#101014"), plan, "bg")
    known_top = {"size", "fps", "bg", "voice", "cast", "music", "captions", "transition", "pad", "scenes",
                 "layers", "audio", "duration", "title", "comment", "gap", "lead"}
    for k in raw:
        if k not in known_top:
            plan.warnings.append(f"top level: unknown key {k!r} (ignored)")
    vdef = _norm_voice(raw.get("voice"))
    cast = {k: _norm_voice(v) for k, v in (raw.get("cast") or {}).items()}
    cast_captions = {}
    for name, v in cast.items():  # caption look per speaker lives next to its voice; keep it out of the TTS config
        cc = v.pop("caption", None)
        if cc is None:
            continue
        cc = {"highlight": cc} if isinstance(cc, str) else dict(cc)
        for k in cc:
            if k not in SPEAKER_CAPTION_KEYS:
                plan.warnings.append(f"cast.{name}.caption: unknown key {k!r} (ignored). Keys: "
                                     f"{', '.join(sorted(SPEAKER_CAPTION_KEYS))}")
        cast_captions[name] = {k: cc[k] for k in cc if k in SPEAKER_CAPTION_KEYS}
    default_tr = raw.get("transition", "none")
    pad_default = float(raw.get("pad", 0.35))
    gap_default = float(raw.get("gap", 0.18))
    lead_default = float(raw.get("lead", 0.12))
    env_tracks = []
    t = 0.0
    scenes_raw = raw.get("scenes") or []
    for i, sc in enumerate(scenes_raw):
        where = f"scenes[{i}]"
        if not isinstance(sc, dict):
            raise ReelError(f"{where}: must be an object")
        for k in sc:
            if k not in {"say", "voice", "speaker", "dur", "pad", "bg", "video", "layers", "sfx", "transition",
                         "captions", "comment", "min_dur", "lead", "gap", "id", "dim", "camera"}:
                plan.warnings.append(f"{where}: unknown key {k!r} (ignored)")
        scene = {"idx": i, "start": t, "bg": _prep_bg(_scene_bg(sc, raw), plan, where + ".bg"), "video": None, "layers": [],
                 "captions": sc.get("captions", True), "dim": sc.get("dim")}
        cursor = float(sc.get("lead", lead_default))
        voice_end = 0.0
        swords = []
        for k, ln in enumerate(_lines(sc.get("say"), sc.get("speaker"), cast)):
            spk = ln.get("speaker")
            vcfg = {**vdef, **cast.get(spk, {}), **_norm_voice(sc.get("voice")), **_norm_voice(ln.get("voice"))}
            for key in ("speed", "fx", "lang", "volume"):
                if key in ln:
                    vcfg[key] = ln[key]
            vname = vcfg.get("voice", "af_heart")
            lang = vcfg.get("lang") or voice.LANG_BY_PREFIX.get(vname[:1], "en-us")
            wav = voice.synth(ln["text"], vname, vcfg.get("speed", 1.0), lang, vcfg.get("fx"))
            d = media_info(wav)["duration"]
            at = t + cursor + float(ln.get("delay", 0))
            for w in align.align_script(ln["text"], wav, lang):
                swords.append({"w": w["w"], "start": round(at + w["start"], 3), "end": round(at + w["end"], 3),
                               "scene": i, "speaker": spk, "line": k})
            plan.audio.append({"path": str(wav), "at": at, "volume": float(vcfg.get("volume", 1.0)), "kind": "voice"})
            env_tracks.append((spk, str(wav), at, 0.0, None))
            voice_end = at + d - t
            cursor = voice_end + float(ln.get("gap", sc.get("gap", gap_default)))
        vid = sc.get("video")
        vdur = 0.0
        if vid:
            v = {"src": vid} if isinstance(vid, str) else dict(vid)
            p = resolve_path(v["src"], plan.base)
            info = media_info(p)
            if not info["has_video"]:
                raise ReelError(f"{where}: {p} has no video stream")
            if v.get("trim"):
                v["in"], v["out"] = (list(v["trim"]) + [None])[:2]
            vin = parse_time(v.get("in", 0) or 0)
            vout = parse_time(v.get("out")) if v.get("out") is not None else info["duration"]
            if vout <= vin:
                raise ReelError(f"{where}: video out ({vout}) must be after in ({vin})")
            speed = float(v.get("speed", 1.0))
            vdur = (vout - vin) / speed
            vol = v.get("volume", 0.25 if sc.get("say") else 1.0)
            scene["video"] = {"src": str(p), "in": vin, "out": vout, "speed": speed, "fit": v.get("fit", "cover"),
                              "loop": bool(v.get("loop", False)), "info": info}
            if info["has_audio"] and not v.get("mute") and float(vol) > 0:
                plan.audio.append({"path": str(p), "at": t, "start": vin, "dur": vout - vin, "volume": float(vol),
                                   "speed": speed, "kind": "video"})
            if v.get("transcribe"):
                for w in align.transcribe_file(p, vin, vout - vin):
                    swords.append({"w": w["w"], "start": round(t + w["start"] / speed, 3),
                                   "end": round(t + w["end"] / speed, 3), "scene": i,
                                   "speaker": sc.get("speaker"), "line": -1})
                if info["has_audio"] and speed == 1.0:
                    env_tracks.append((sc.get("speaker"), str(p), t, vin, vout - vin))
        if sc.get("dur") is not None:
            dur = parse_time(sc["dur"])
        else:
            dur = max(voice_end + float(sc.get("pad", pad_default)) if voice_end else 0.0, vdur)
            if dur <= 0:
                dur = 3.0
            dur = max(dur, float(sc.get("min_dur", 0)))
        scene["dur"] = dur
        scene["end"] = t + dur
        tr = sc.get("transition", default_tr) if i > 0 else "none"
        if isinstance(tr, str):
            tr = {"type": tr}
        tr = dict(tr or {"type": "none"})
        if tr["type"] not in TRANSITIONS:
            raise ReelError(f"{where}: unknown transition {tr['type']!r}. Options: {', '.join(TRANSITIONS)}")
        tr.setdefault("dur", 0.35 if tr["type"] not in ("flash",) else 0.3)
        tr["dur"] = min(float(tr["dur"]), dur * 0.5)
        scene["transition"] = tr
        scene["words"] = swords
        plan.words.extend(swords)
        plan.scenes.append(scene)
        # sfx & layers resolved below once words are known
        scene["_raw"] = sc
        t += dur
    explicit_total = parse_time(raw.get("duration")) if raw.get("duration") is not None else None
    total = t
    gcue = Cue(0.0, explicit_total or total or 0.0, plan.words)
    # global audio first (may extend total when no scenes)
    for j, a in enumerate(raw.get("audio") or []):
        at = gcue(a.get("at", 0), 0.0)
        plan.audio.append(_audio_entry(a, at, plan, f"audio[{j}]"))
    if explicit_total is not None:
        total = explicit_total
    elif not scenes_raw:
        ends = [parse_time(L.get("end")) for L in raw.get("layers") or [] if isinstance(L.get("end"), (int, float))]
        ends += [a["at"] + a.get("_len", 0) for a in plan.audio]
        total = max(ends) if ends else 5.0
    plan.total = round(total, 3)
    for sc in plan.scenes:
        cue = Cue(sc["start"], sc["end"], sc["words"])
        raw_sc = sc.pop("_raw")
        if raw_sc.get("camera"):
            cam = dict(raw_sc["camera"])
            for k in ("zoom", "x", "y", "rot", "shake", "rx", "ry"):
                v = cam.get(k)
                if isinstance(v, list):
                    cam[k] = [[round(cue(kk[0], sc["start"]) - sc["start"], 4) if isinstance(kk[0], str) else kk[0]] + list(kk[1:]) for kk in v]
            punch = cam.get("punch") or []
            if isinstance(punch, (str, int, float)):
                punch = [punch]
            cam["_punch"] = [cue(pp, sc["start"]) - sc["start"] for pp in punch]
            sc["camera"] = cam
        for j, L in enumerate(raw_sc.get("layers") or []):
            sc["layers"].append(_prep_layer(L, cue, sc["end"], plan, f"scenes[{sc['idx']}].layers[{j}]", sc["idx"]))
        for j, s in enumerate(raw_sc.get("sfx") or []):
            if isinstance(s, str):
                s = {"sfx": s}
            s = dict(s)
            if "name" in s:
                s["sfx"] = s.pop("name")
            at = cue(s.get("at", 0), sc["start"])
            plan.audio.append(_audio_entry(s, at, plan, f"scenes[{sc['idx']}].sfx[{j}]"))
        # auto whoosh on transitions
        if sc["transition"]["type"] not in ("none", "cut") and sc["transition"].get("sfx", True):
            name = sc["transition"].get("sfx") if isinstance(sc["transition"].get("sfx"), str) else (
                "whoosh" if sc["transition"]["type"] not in ("fade", "flash") else None)
            if name:
                plan.audio.append(_audio_entry({"sfx": name, "volume": 0.45}, max(0, sc["start"] - 0.25), plan, "transition"))
    gcue = Cue(0.0, plan.total, plan.words)
    for j, L in enumerate(raw.get("layers") or []):
        plan.layers.append(_prep_layer(L, gcue, plan.total, plan, f"layers[{j}]", None))
    # envelopes for lip-sync
    n = int(plan.total * plan.fps) + 2
    env = {"*": np.zeros(n, np.float32)}
    for spk, p, at, st, d in env_tracks:
        e = align.envelope(p, plan.fps, st, d)
        o = int(round(at * plan.fps))
        if o >= n:
            continue
        e = e[: n - o]
        for key in {"*", spk} - {None}:
            arr = env.setdefault(key, np.zeros(n, np.float32))
            np.maximum(arr[o:o + len(e)], e, out=arr[o:o + len(e)])
    plan.env = env
    # captions
    cap = raw.get("captions", True if plan.words else False)
    if cap:
        if cap is True:
            cap = {"style": "bold"}
        elif isinstance(cap, str):
            cap = {"style": cap}
        style = cap.get("style", "bold")
        if style not in CAPTION_STYLES:
            raise ReelError(f"unknown caption style {style!r}. Options: {', '.join(CAPTION_STYLES)}")
        for k in cap:
            if k not in CAPTION_KEYS:
                plan.warnings.append(f"captions: unknown key {k!r} (ignored). Keys: {', '.join(sorted(CAPTION_KEYS))}")
        c = {**CAPTION_STYLES[style], **cap, "style": style}
        # per-speaker looks: explicit cast.<name>.caption, plus auto colors when `speakers` is on
        spk = {}
        order = list(cast) + [w["speaker"] for w in plan.words if w.get("speaker") and w["speaker"] not in cast]
        auto = c.get("speakers")
        palette = auto if isinstance(auto, list) else SPEAKER_PALETTE
        n = 0
        for name in dict.fromkeys(order):
            o = dict(cast_captions.get(name, {}))
            if auto and "highlight" not in o:
                o["highlight"] = palette[n % len(palette)]
                n += 1
            if o or c.get("tags"):
                o.setdefault("label", str(name).upper())
                spk[name] = o
        c["_speakers"] = spk
        plan.captions = c
        eligible = [w for w in plan.words if plan.scenes[w["scene"]]["captions"] is not False]
        plan.chunks = make_chunks(eligible, int(c["words"]), int(c["chars"]), plan)
    # music
    m = raw.get("music")
    if m:
        if isinstance(m, str):
            m = {"style": m} if m in music.STYLES else {"src": m}
        m = dict(m)
        has_voice = any(a["kind"] == "voice" for a in plan.audio)
        vol = float(m.get("volume", 0.22 if has_voice else 0.6))
        if m.get("src"):
            p = resolve_path(m["src"], plan.base)
            if not p.exists():
                raise ReelError(f"music file not found: {p}")
            plan.music = {"path": str(p), "volume": vol, "start": parse_time(m.get("start", 0)),
                          "duck": m.get("duck", has_voice), "loop": m.get("loop", True)}
        else:
            if not quiet:
                log(f"[reel] music: {m.get('style', 'lofi')} seed={m.get('seed', 0)}")
            mp = music.generate(m.get("style", "lofi"), plan.total, int(m.get("seed", 0)), m.get("bpm"),
                                m.get("key"), m.get("scale"))
            plan.music = {"path": str(mp), "volume": vol, "start": 0.0, "duck": m.get("duck", has_voice), "loop": False}
        plan.music["fade_out"] = float(m.get("fade_out", 0.6))
        plan.music["fade_in"] = float(m.get("fade_in", 0.0))
    if not quiet:
        for w in plan.warnings:
            log(f"[reel] warning: {w}")
    return plan


def _audio_entry(a, at, plan, where):
    a = dict(a)
    vol = float(a.get("volume", 0.8 if a.get("sfx") else 1.0))
    if a.get("sfx"):
        p = sfx.make(a["sfx"], a.get("pitch", 1.0), a.get("dur"), int(a.get("seed", 0)))
        kind = "sfx"
    elif a.get("src"):
        p = resolve_path(a["src"], plan.base)
        if not p.exists():
            raise ReelError(f"{where}: file not found: {p}")
        kind = "file"
    else:
        raise ReelError(f"{where}: audio entry needs 'sfx' (name) or 'src' (file)")
    e = {"path": str(p), "at": at, "volume": vol, "kind": kind}
    if a.get("start") is not None:
        e["start"] = parse_time(a["start"])
    if a.get("dur") is not None and not a.get("sfx"):
        e["dur"] = parse_time(a["dur"])
    for k in ("fade_in", "fade_out"):
        if a.get(k):
            e[k] = float(a[k])
    e["_len"] = media_info(p)["duration"] if kind != "sfx" else 1.0
    return e


def make_chunks(words, max_words, max_chars, plan):
    chunks, cur = [], []

    def flush():
        if cur:
            chunks.append({"words": list(cur)})
            cur.clear()

    for i, w in enumerate(words):
        if cur:
            prev = cur[-1]
            text_len = sum(len(x["w"]) + 1 for x in cur) + len(w["w"])
            if (len(cur) >= max_words or text_len > max_chars or w["scene"] != prev["scene"]
                    or w.get("speaker") != prev.get("speaker")
                    or w["start"] - prev["end"] > 0.7 or re.search(r"[.!?;:]$", prev["w"])
                    or (re.search(r",$", prev["w"]) and len(cur) >= 2)):
                flush()
        cur.append(w)
    flush()
    for c in chunks:
        c["start"] = c["words"][0]["start"]
    for k, c in enumerate(chunks):
        nxt = chunks[k + 1]["start"] if k + 1 < len(chunks) else None
        sc_end = plan.scenes[c["words"][-1]["scene"]]["end"]
        end = c["words"][-1]["end"] + 0.45
        if nxt is not None:
            end = min(end, nxt)
        c["end"] = max(min(end, sc_end), c["start"] + 0.2)
        c["text"] = " ".join(w["w"] for w in c["words"])
        c["speaker"] = c["words"][0].get("speaker")
    return chunks


def summary(plan: Plan) -> str:
    out = [f"duration {plan.total:.2f}s  size {plan.W}x{plan.H}  fps {plan.fps}  scenes {len(plan.scenes)}  "
           f"words {len(plan.words)}  layers {sum(len(s['layers']) for s in plan.scenes) + len(plan.layers)}"]
    for sc in plan.scenes:
        tr = sc["transition"]["type"]
        line = f"  scene {sc['idx']}: {sc['start']:.2f}-{sc['end']:.2f} ({sc['dur']:.2f}s)" + (f" [{tr}]" if tr not in ("none", "cut") else "")
        if sc["video"]:
            v = sc["video"]
            line += f" video {Path(v['src']).name} {v['in']:.2f}-{v['out']:.2f}"
        out.append(line)
        if sc["words"]:
            out.append("     " + " ".join(f"{w['w']}@{w['start']:.2f}" for w in sc["words"]))
    if plan.music:
        out.append(f"  music: {Path(plan.music['path']).name} vol {plan.music['volume']}")
    sfxs = [a for a in plan.audio if a["kind"] == "sfx"]
    if sfxs:
        out.append("  sfx: " + ", ".join(f"{Path(a['path']).name.split('-')[0]}@{a['at']:.2f}" for a in sfxs))
    return "\n".join(out)


def write_srt(plan: Plan, path):
    """Subtitles for YouTube closed captions: one cue per caption chunk (or ~7-word groups if captions are off)."""
    chunks = plan.chunks or make_chunks(plan.words, 7, 42, plan)

    def ts(t):
        ms = int(round(max(0.0, t) * 1000))
        h, ms = divmod(ms, 3600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    tags = bool(plan.captions and plan.captions.get("tags"))
    spk = (plan.captions or {}).get("_speakers", {})

    def text(c):
        who = c.get("speaker")
        if tags and who:  # YouTube CC convention: speaker label in front of the line
            return f"[{spk.get(who, {}).get('label', str(who).upper())}] {c['text']}"
        return c["text"]
    out = [f"{i}\n{ts(c['start'])} --> {ts(c['end'])}\n{text(c)}\n" for i, c in enumerate(chunks, 1)]
    Path(path).write_text("\n".join(out))
    return path
