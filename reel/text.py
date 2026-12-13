"""Fonts (bundled + system), HarfBuzz shaping with emoji/script fallback, multi-line layout."""
from __future__ import annotations

import functools
import re
import subprocess
from pathlib import Path

import skia
import uharfbuzz as hb

from .util import ASSETS, ReelError, log

WEIGHTS = {"thin": 100, "hairline": 100, "extralight": 200, "ultralight": 200, "light": 300, "regular": 400,
           "normal": 400, "book": 400, "medium": 500, "semibold": 600, "demibold": 600, "bold": 700,
           "extrabold": 800, "ultrabold": 800, "heavy": 900, "black": 900}
FC_STYLE = {100: "thin", 200: "extralight", 300: "light", 400: "regular", 500: "medium", 600: "semibold",
            700: "bold", 800: "extrabold", 900: "black"}
DEFAULT_FONT = "Poppins ExtraBold"


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


@functools.lru_cache(None)
def local_fonts() -> dict:
    """family key -> list of (weight|None for variable, path)"""
    out: dict = {}
    for p in sorted((ASSETS / "fonts").glob("*.[ot]tf")):
        stem = p.stem
        var = "[" in stem
        fam = stem.split("[")[0]
        w = 400
        if "-" in fam:
            fam, sty = fam.rsplit("-", 1)
            w = WEIGHTS.get(sty.lower(), 400)
        fam_spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", fam)
        for k in {_key(fam), _key(fam_spaced)}:
            out.setdefault(k, []).append((None if var else w, str(p)))
    return out


def list_fonts():
    names = {}
    seen = set()
    for k, items in local_fonts().items():
        for w, p in items:
            if (w, p) in seen:
                continue
            seen.add((w, p))
            fam = _fontmgr().makeFromFile(p).getFamilyName()
            names.setdefault(fam, set()).add("100-900 (variable)" if w is None else FC_STYLE.get(w, str(w)))
    return {k: sorted(v) for k, v in sorted(names.items())}


def parse_spec(spec: str):
    toks = spec.strip().split()
    weight = 400
    if len(toks) > 1:
        last = toks[-1].lower()
        if last in WEIGHTS:
            weight = WEIGHTS[last]
            toks = toks[:-1]
        elif last.isdigit() and 100 <= int(last) <= 1000:
            weight = int(last)
            toks = toks[:-1]
    return " ".join(toks), weight


@functools.lru_cache(None)
def fc_match(family: str, weight: int):
    style = FC_STYLE.get(min(FC_STYLE, key=lambda w: abs(w - weight)))
    try:
        r = subprocess.run(["fc-match", "-f", "%{file}\n%{family}", f"{family}:{style}"],
                           capture_output=True, text=True, timeout=10)
    except Exception:
        return None
    lines = r.stdout.split("\n")
    if len(lines) >= 2 and lines[0]:
        fams = [_key(f) for f in lines[1].split(",")]
        if _key(family) in fams:
            return lines[0]
    return None


@functools.lru_cache(None)
def _fontmgr():
    # Custom (directory-less) manager: never initializes Skia's bundled fontconfig, which is older than the
    # system's config files and spams parse warnings. Font lookup by name is done with the system `fc-match`.
    return skia.FontMgr.New_Custom_Empty()


class Face:
    """One font file (+ optional weight variation) usable by HarfBuzz and Skia."""

    def __init__(self, path: str, wght: int | None = None):
        self.path = path
        data = Path(path).read_bytes()
        self.hb_face = hb.Face(hb.Blob(data))
        self.upem = self.hb_face.upem
        self.hb_font = hb.Font(self.hb_face)
        self.hb_font.scale = (self.upem, self.upem)
        tf = _fontmgr().makeFromFile(path)
        if tf is None:
            raise ReelError(f"cannot load font {path}")
        if wght is not None:
            axes = {a.tag: a for a in (tf.getVariationDesignParameters() or [])}
            tag = 0x77676874  # 'wght'
            if tag in axes:
                w = max(axes[tag].min, min(axes[tag].max, float(wght)))
                self.hb_font.set_variations({"wght": w})
                vp = skia.FontArguments.VariationPosition
                # keep every pybind object alive until makeClone returns (they hold raw pointers)
                coord = vp.Coordinate(tag, w)
                coords = vp.Coordinates([coord])
                pos = vp(coords)
                fa = skia.FontArguments()
                fa.setVariationDesignPosition(pos)
                tf = tf.makeClone(fa)
                del coord, coords, pos, fa
        self.tf = tf
        self.is_emoji = "emoji" in Path(path).name.lower()
        self._fonts = {}

    def has(self, cp: int) -> bool:
        return self.hb_font.get_nominal_glyph(cp) is not None

    def font(self, size: float) -> skia.Font:
        key = round(size, 2)
        f = self._fonts.get(key)
        if f is None:
            f = skia.Font(self.tf, size)
            f.setSubpixel(True)
            f.setEdging(skia.Font.Edging.kAntiAlias)
            f.setHinting(skia.FontHinting.kNone)
            if len(self._fonts) > 64:
                self._fonts.clear()
            self._fonts[key] = f
        return f

    def shape(self, text: str, size: float, tracking=0.0):
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.hb_font, buf, {"kern": True, "liga": True})
        sc = size / self.upem
        glyphs, pos = [], []
        x = 0.0
        for info, p in zip(buf.glyph_infos, buf.glyph_positions):
            glyphs.append(info.codepoint)
            pos.append((x + p.x_offset * sc, -p.y_offset * sc))
            x += p.x_advance * sc + tracking
        return glyphs, pos, x

    def metrics(self, size):
        m = self.font(size).getMetrics()
        return -m.fAscent, m.fDescent


@functools.lru_cache(None)
def get_face(spec: str) -> Face:
    spec = spec or DEFAULT_FONT
    p = Path(spec).expanduser()
    if p.suffix.lower() in (".ttf", ".otf", ".ttc") and p.exists():
        return Face(str(p))
    family, weight = parse_spec(spec)
    loc = local_fonts().get(_key(family))
    if loc:
        var = [pp for w, pp in loc if w is None]
        if var:
            return Face(var[0], weight)
        w, pp = min(loc, key=lambda e: abs(e[0] - weight))
        return Face(pp)
    path = fc_match(family, weight)
    if path:
        return Face(path)
    log(f"[reel] font {spec!r} not found; using {DEFAULT_FONT}. `reel fonts` lists bundled fonts.")
    return get_face(DEFAULT_FONT)


@functools.lru_cache(None)
def fallbacks():
    out = []
    for fam, w in (("Noto Color Emoji", 400), ("Noto Sans", 700), ("DejaVu Sans", 700),
                   ("Noto Sans Symbols 2", 400), ("Noto Sans Symbols", 400), ("Noto Sans CJK SC", 700),
                   ("Noto Sans Arabic", 700), ("Noto Sans Devanagari", 700)):
        path = fc_match(fam, w)
        if path:
            try:
                out.append(Face(path))
            except Exception:
                pass
    return out


def _joiner(cp):
    return cp in (0x200D, 0xFE0F, 0xFE0E, 0x20E3) or 0x1F3FB <= cp <= 0x1F3FF or 0xE0020 <= cp <= 0xE007F \
        or 0x0300 <= cp <= 0x036F


def _emojiish(cp):
    return cp >= 0x1F000 or 0x2600 <= cp <= 0x27BF or 0x2B00 <= cp <= 0x2BFF or cp in (0x2764, 0x203C, 0x2049)


def runs_for(text: str, face: Face):
    """Split text into (Face, substring) runs with glyph fallback."""
    out = []
    cur_face, buf = None, ""
    cps = [ord(c) for c in text]
    for i, ch in enumerate(text):
        cp = cps[i]
        if _joiner(cp) and cur_face is not None:
            buf += ch
            continue
        nxt_vs16 = i + 1 < len(cps) and cps[i + 1] == 0xFE0F
        f = None
        if _emojiish(cp) or nxt_vs16:
            for fb in fallbacks():
                if fb.is_emoji and fb.has(cp):
                    f = fb
                    break
        if f is None:
            if face.has(cp) or ch.isspace():
                f = face
            else:
                f = next((fb for fb in fallbacks() if fb.has(cp)), face)
        if f is not cur_face and buf:
            out.append((cur_face, buf))
            buf = ""
        cur_face = f
        buf += ch
    if buf:
        out.append((cur_face, buf))
    return out


class Word:
    __slots__ = ("text", "width", "runs", "_blob", "size")

    def __init__(self, text, face: Face, size, tracking=0.0):
        self.text = text
        self.size = size
        self.runs = []  # (Face, glyphs, positions)
        x = 0.0
        for f, s in runs_for(text, face):
            g, pos, adv = f.shape(s, size, tracking)
            self.runs.append((f, g, [(px + x, py) for px, py in pos]))
            x += adv
        self.width = x
        self._blob = None

    def blob(self, upto: int | None = None):
        """TextBlob of the word (optionally only the first `upto` glyphs)."""
        if upto is None and self._blob is not None:
            return self._blob
        b = skia.TextBlobBuilder()
        n = 0
        for f, g, pos in self.runs:
            if upto is not None:
                if n >= upto:
                    break
                k = min(len(g), upto - n)
                g, pos = g[:k], pos[:k]
            n += len(g)
            if g:
                b.allocRunPos(f.font(self.size), g, [skia.Point(px, py) for px, py in pos])
        blob = b.make()
        if upto is None:
            self._blob = blob
        return blob

    def nglyphs(self):
        return sum(len(g) for _, g, _ in self.runs)


class Layout:
    """Word-wrapped block. Coordinates: block top-left = (0,0); each placed word has x and baseline y."""

    def __init__(self, text: str, font: str = None, size: float = 80, width: float | None = None,
                 align="center", line_height=1.18, tracking=0.0, upper=False, word_space=1.0):
        self.face = get_face(font or DEFAULT_FONT)
        self.size = size
        if upper:
            text = text.upper()
        self.text = text
        asc, desc = self.face.metrics(size)
        self.asc, self.desc = asc, desc
        self.lh = size * line_height
        space = (self.face.shape(" ", size)[2] + tracking) * word_space
        self.lines = []  # list of [Word...]
        for para in text.split("\n"):
            line, lw = [], 0.0
            for wtxt in para.split():
                w = word(wtxt, self.face, size, tracking)
                add = w.width + (space if line else 0)
                if width and line and lw + add > width:
                    self.lines.append(line)
                    line, lw = [w], w.width
                else:
                    line.append(w)
                    lw += add
            self.lines.append(line)
        self.space = space
        self.line_widths = [sum(w.width for w in ln) + space * max(0, len(ln) - 1) for ln in self.lines]
        self.w = max(self.line_widths) if self.line_widths else 0
        n = len(self.lines)
        self.h = asc + desc + self.lh * (n - 1)
        self.placed = []  # (word, x, baseline, line_idx, word_idx_global)
        gi = 0
        for li, ln in enumerate(self.lines):
            lw = self.line_widths[li]
            x0 = {"left": 0, "right": self.w - lw}.get(align, (self.w - lw) / 2)
            y = asc + li * self.lh
            x = x0
            for w in ln:
                self.placed.append((w, x, y, li, gi))
                gi += 1
                x += w.width + space

    def nglyphs(self):
        return sum(w.nglyphs() for w, *_ in self.placed)


_wc: dict = {}


def word(text: str, face: Face, size: float, tracking=0.0) -> Word:
    """Shaped word, cached per (text, face, size)."""
    k = (text, id(face), round(size, 2), tracking)
    w = _wc.get(k)
    if w is None:
        if len(_wc) > 6000:
            _wc.clear()
        w = _wc[k] = Word(text, face, size, tracking)
    return w
