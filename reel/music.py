"""Procedural background music: seeded composer -> MIDI -> FluidSynth (GeneralUser GS) -> wav.

Every style has chord progressions, an arrangement of parts (chords/bass/lead/pad/arp/timpani) and
drum grooves. Same (style, seed, duration, bpm, key) always gives the same track.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from .util import ASSETS, SR, ReelError, cache_dir, load_audio, measure_lufs, run, save_wav, sha, soft_limit

TPB = 480
T16 = TPB // 4
BAR = TPB * 4

SCALES = {
    "major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10], "dorian": [0, 2, 3, 5, 7, 9, 10],
    "harmonic": [0, 2, 3, 5, 7, 8, 11], "lydian": [0, 2, 4, 6, 7, 9, 11], "mixolydian": [0, 2, 4, 5, 7, 9, 10],
}
NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# drum grooves: GM note -> 16 steps. X=accent x=normal o=soft r=32nd roll .=rest
GROOVES = {
    "boombap": {36: "x.........x.....", 38: "....x.......x...", 42: "x.o.x.o.x.o.x.oo", 37: "..............o."},
    "four": {36: "x...x...x...x...", 39: "....x.......x...", 42: "o.o.o.o.o.o.o.o.", 46: "..x...x...x...x."},
    "trap": {36: "x......x..x.....", 39: "........X.......", 38: "........o.......", 42: "xoxoxoxoxoxoxoxo"},
    "epic": {36: "X.......x.x.....", 41: "....x.......x.x.", 45: "..........x....o", 38: "....o.......o..."},
    "funny": {76: "x...x...x...x...", 77: "..o...o...o...o.", 37: "....x.......x...", 36: "x.......x......."},
    "happy": {36: "x.......x.......", 39: "....x.......x...", 70: "oooooooooooooooo", 54: "..o...o...o...o."},
    "suspense": {36: "x..o............", 42: "........o......."},
    "chill": {36: "o.......o.......", 37: "....o.......o...", 70: "..o...o...o...o."},
    "retro": {36: "x...x...x...x...", 38: "....x.......x...", 42: "..x...x...x...x."},
    "rock": {36: "x.....x.x.......", 38: "....X.......X...", 42: "x.x.x.x.x.x.x.x."},
}
FILLS = {
    "default": {38: "............xxxx"},
    "trap": {42: "............rrrr"},
    "epic": {41: "........x.x.xxxx", 45: "............x.x."},
    "funny": {76: "............xxxx"},
    "boombap": {38: "..............xx"},
}

STYLES = {
    "lofi": dict(bpm=78, scale="major", keys=[2, 5, 7, 10], sev=True, swing8=0.17,
                 progs=[[1, 4, 0, 5], [3, 2, 1, 0], [5, 1, 4, 0], [0, 5, 1, 4]], drums="boombap", kit=0,
                 parts=[dict(role="chords", prog=4, pat="lofi", oct=4, vel=72),
                        dict(role="bass", prog=33, pat="lofi", oct=2, vel=92),
                        dict(role="lead", prog=11, oct=5, vel=60, density=0.32, legato=0.9)],
                 post="lofi", desc="dusty jazzy hip-hop beat, Rhodes + vibes (study/chill facts)"),
    "upbeat": dict(bpm=118, scale="major", keys=[0, 2, 7, 9], sev=False,
                   progs=[[0, 4, 5, 3], [5, 3, 0, 4], [0, 5, 3, 4], [3, 4, 0, 5]], drums="four", kit=0,
                   parts=[dict(role="chords", prog=0, pat="pop8", oct=4, vel=78),
                          dict(role="pad", prog=89, pat="sustain", oct=4, vel=45),
                          dict(role="bass", prog=38, pat="eighths", oct=2, vel=96),
                          dict(role="lead", prog=80, oct=5, vel=62, density=0.5, legato=0.7)],
                   post="punch", desc="bright pop, four-on-the-floor (tutorials, hype facts, vlogs)"),
    "epic": dict(bpm=92, scale="minor", keys=[2, 4, 9, 0], sev=False,
                 progs=[[0, 5, 2, 6], [0, 6, 5, 4], [0, 3, 5, 6], [5, 6, 0, 0]], drums="epic", kit=48,
                 parts=[dict(role="chords", prog=48, pat="pulse8", oct=3, vel=84),
                        dict(role="pad", prog=52, pat="sustain", oct=4, vel=58),
                        dict(role="bass", prog=43, pat="root", oct=2, vel=92),
                        dict(role="timp", prog=47, oct=2, vel=100),
                        dict(role="lead", prog=61, oct=4, vel=92, density=0.22, legato=1.0)],
                 post="punch", desc="cinematic trailer: strings, brass, choir, taiko (history, motivation)"),
    "suspense": dict(bpm=76, scale="harmonic", keys=[2, 4, 9], sev=False, bpc=2,
                     progs=[[0, 5, 0, 4], [0, 3, 5, 4], [0, 1, 0, 4]], drums="suspense", kit=0,
                     parts=[dict(role="pad", prog=44, pat="sustain", oct=3, vel=62),
                            dict(role="chords", prog=45, pat="arp8", oct=4, vel=70),
                            dict(role="bass", prog=43, pat="root", oct=2, vel=72),
                            dict(role="lead", prog=8, oct=5, vel=58, density=0.14, legato=1.0)],
                     post="dark", desc="dark mystery/true-crime tension, pizzicato + tremolo"),
    "funny": dict(bpm=112, scale="major", keys=[0, 5, 7, 10], sev=False,
                  progs=[[0, 3, 4, 0], [0, 5, 1, 4], [0, 0, 3, 4], [3, 0, 4, 0]], drums="funny", kit=0,
                  parts=[dict(role="chords", prog=45, pat="offbeat", oct=4, vel=82),
                         dict(role="bass", prog=70, pat="pizz", oct=2, vel=96),
                         dict(role="lead", prog=71, oct=5, vel=78, density=0.48, legato=0.45),
                         dict(role="arp", prog=13, pat="sparkle", oct=5, vel=55)],
                  post=None, desc="quirky cartoon: pizzicato, bassoon, clarinet, woodblocks (comedy)"),
    "chill": dict(bpm=84, scale="major", keys=[0, 5, 7, 9], sev=True,
                  progs=[[0, 3, 5, 3], [3, 0, 4, 5], [0, 2, 3, 4], [5, 3, 0, 4]], drums="chill", kit=0,
                  parts=[dict(role="pad", prog=89, pat="sustain", oct=4, vel=55),
                         dict(role="chords", prog=0, pat="arp8", oct=4, vel=58),
                         dict(role="bass", prog=32, pat="half", oct=2, vel=78),
                         dict(role="lead", prog=108, oct=5, vel=66, density=0.26, legato=0.9)],
                  post="soft", desc="calm ambient piano + pad + kalimba (relaxing, nature, ASMR)"),
    "hype": dict(bpm=140, scale="minor", keys=[1, 2, 6, 8], sev=False, bpc=2,
                 progs=[[0, 5, 2, 6], [0, 0, 5, 6], [0, 5, 0, 6]], drums="trap", kit=25,
                 parts=[dict(role="pad", prog=50, pat="sustain", oct=4, vel=50),
                        dict(role="bass", prog=38, pat="808", oct=2, vel=112),
                        dict(role="lead", prog=10, oct=5, vel=72, density=0.55, legato=0.6)],
                 post="punch", desc="trap/hip-hop, 808s + hi-hat rolls + bells (gaming, money, flex)"),
    "happy": dict(bpm=104, scale="major", keys=[0, 2, 7, 9], sev=False,
                  progs=[[0, 4, 5, 3], [0, 3, 0, 4], [3, 4, 0, 0], [0, 5, 3, 4]], drums="happy", kit=0,
                  parts=[dict(role="chords", prog=24, pat="strum", oct=3, vel=80),
                         dict(role="bass", prog=32, pat="half", oct=2, vel=86),
                         dict(role="lead", prog=9, oct=5, vel=68, density=0.42, legato=0.7)],
                  post=None, desc="sunny acoustic guitar, glockenspiel, claps (cooking, wholesome)"),
    "sad": dict(bpm=68, scale="minor", keys=[2, 4, 9, 11], sev=False,
                progs=[[0, 5, 2, 6], [0, 3, 5, 4], [5, 3, 0, 4]], drums=None, kit=0,
                parts=[dict(role="chords", prog=0, pat="arp8", oct=3, vel=64),
                       dict(role="pad", prog=48, pat="sustain", oct=4, vel=48, enter=4),
                       dict(role="lead", prog=42, oct=4, vel=74, density=0.22, legato=1.0)],
                post="soft", desc="emotional piano + cello + strings (stories, sad facts, memorial)"),
    "retro": dict(bpm=132, scale="major", keys=[0, 2, 9, 7], sev=False,
                  progs=[[0, 5, 3, 4], [5, 3, 0, 4], [0, 4, 5, 3]], drums="retro", kit=24,
                  parts=[dict(role="chords", prog=80, pat="arp16", oct=4, vel=52),
                         dict(role="bass", prog=38, pat="bounce", oct=2, vel=92),
                         dict(role="lead", prog=80, oct=5, vel=72, density=0.6, legato=0.8)],
                  post="crush", desc="8-bit chiptune arcade (gaming, retro, pixel art)"),
    "rock": dict(bpm=124, scale="mixolydian", keys=[4, 9, 2, 7], sev=False,
                 progs=[[0, 6, 3, 0], [0, 3, 4, 3], [5, 3, 0, 4]], drums="rock", kit=16,
                 parts=[dict(role="chords", prog=30, pat="power8", oct=3, vel=92),
                        dict(role="bass", prog=34, pat="eighths", oct=2, vel=96),
                        dict(role="lead", prog=29, oct=4, vel=82, density=0.4, legato=0.8)],
                 post="punch", desc="driving rock, distorted guitar (sports, cars, action)"),
}


class Composer:
    def __init__(self, style: str, seed=0, key=None, bpm=None, scale=None):
        if style not in STYLES:
            raise ReelError(f"unknown music style {style!r}. Options: {', '.join(STYLES)}")
        self.st = STYLES[style]
        self.style = style
        self.rng = np.random.default_rng(seed * 7919 + sum(map(ord, style)))
        self.bpm = float(bpm or self.st["bpm"])
        if key is None:
            self.root = int(self.rng.choice(self.st["keys"]))
        elif isinstance(key, str):
            k = key.strip().capitalize().replace("b", "b")
            alias = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb"}
            k = alias.get(k, k)
            if k not in NOTE_NAMES:
                raise ReelError(f"bad key {key!r}; use one of {NOTE_NAMES}")
            self.root = NOTE_NAMES.index(k)
        else:
            self.root = int(key) % 12
        self.scale = SCALES[scale or self.st["scale"]]
        self.prog = self.st["progs"][int(self.rng.integers(len(self.st["progs"])))]
        self.bpc = self.st.get("bpc", 1)  # bars per chord
        self.notes = {}  # channel -> list of (tick, dur, note, vel)

    # ---------------- harmony helpers
    def degree_pitch(self, d, octave):
        o, i = divmod(d, 7)
        return 12 * (octave + 1 + o) + self.root + self.scale[i]

    def chord(self, degree, octave=4, sev=None):
        sev = self.st["sev"] if sev is None else sev
        ks = [0, 2, 4, 6] if sev else [0, 2, 4]
        return [self.degree_pitch(degree + k, octave) for k in ks]

    def voice(self, notes, prev, center):
        best, cost = None, 1e9
        for inv in range(len(notes)):
            v = sorted(n + (12 if i < inv else 0) for i, n in enumerate(notes))
            for shift in (-12, 0, 12):
                vv = [n + shift for n in v]
                c = abs(np.mean(vv) - center) * 0.6 + (sum(abs(a - b) for a, b in zip(vv, prev)) if prev else 0)
                if c < cost:
                    best, cost = vv, c
        return best

    def add(self, ch, tick, dur, note, vel):
        vel = int(np.clip(vel + self.rng.integers(-6, 7), 1, 127))
        self.notes.setdefault(ch, []).append((int(tick), max(10, int(dur)), int(note), vel))

    def swing(self, step):
        s = 0
        if step % 4 == 2:
            s += self.st.get("swing8", 0) * 2 * T16
        if step % 2 == 1:
            s += self.st.get("swing16", 0) * T16
        return s

    # ---------------- parts
    def part_chords(self, ch, p, bar, t0, deg, prev, final):
        notes = self.voice(self.chord(deg, p["oct"]), prev, 12 * (p["oct"] + 1) + 5)
        v = p["vel"]
        pat = "sustain" if final else p.get("pat", "sustain")
        strum = lambda i: i * 14
        if pat == "sustain":
            if bar % self.bpc == 0 or final:
                for i, n in enumerate(notes):
                    self.add(ch, t0 + strum(i) // 2, BAR * self.bpc - 40, n, v)
        elif pat == "lofi":
            for st, ln, vv in ((0, 6, v), (6, 10, v - 14)):
                for i, n in enumerate(notes):
                    self.add(ch, t0 + st * T16 + self.swing(st) + strum(i), ln * T16 - 30, n, vv)
        elif pat in ("pop8", "power8"):
            hits = [0, 3, 6, 8, 11, 14] if pat == "pop8" else [0, 2, 4, 6, 8, 10, 12, 14]
            ns = notes if pat == "pop8" else [notes[0], notes[0] + 7, notes[0] + 12]
            for j, st in enumerate(hits):
                ln = (hits[j + 1] if j + 1 < len(hits) else 16) - st
                for i, n in enumerate(ns):
                    self.add(ch, t0 + st * T16 + strum(i) // 3, ln * T16 - 25, n, v - (0 if st in (0, 8) else 10))
        elif pat in ("arp8", "arp16", "sparkle"):
            stepn = 2 if pat == "arp8" else 1
            seq = notes + [notes[0] + 12] + notes[1:-1][::-1]
            if pat == "sparkle":
                for st in (2, 10):
                    if self.rng.random() < 0.6:
                        self.add(ch, t0 + st * T16, 2 * T16, int(self.rng.choice(notes)), v)
                return notes
            for j, st in enumerate(range(0, 16, stepn)):
                self.add(ch, t0 + st * T16 + self.swing(st), stepn * T16 * (1.6 if stepn == 2 else 0.9), seq[j % len(seq)],
                         v - (0 if st % 8 == 0 else 8))
        elif pat == "pulse8":
            for st in range(0, 16, 2):
                for n in notes:
                    self.add(ch, t0 + st * T16, 2 * T16 - 50, n, v - (0 if st % 8 == 0 else 14))
        elif pat == "offbeat":
            for st in (2, 6, 10, 14):
                for n in notes:
                    self.add(ch, t0 + st * T16, T16, n, v)
        elif pat == "strum":
            for st, down in ((0, 1), (4, 1), (6, 0), (10, 0), (12, 1), (14, 0)):
                ns = notes + [notes[0] + 12, notes[1] + 12]
                order = ns if down else ns[::-1]
                for i, n in enumerate(order):
                    self.add(ch, t0 + st * T16 + i * 18, 2 * T16 + 60, n, v - (0 if down else 15) - i * 2)
        return notes

    def part_bass(self, ch, p, bar, t0, deg, next_deg, final):
        root = self.degree_pitch(deg, p["oct"])
        fifth = self.degree_pitch(deg + 4, p["oct"])
        v = p["vel"]
        pat = "root" if final else p.get("pat", "root")
        if pat == "root":
            if bar % self.bpc == 0 or final:
                self.add(ch, t0, BAR * self.bpc - 60, root, v)
        elif pat == "half":
            self.add(ch, t0, 8 * T16 - 40, root, v)
            self.add(ch, t0 + 8 * T16, 8 * T16 - 40, fifth if self.rng.random() < 0.5 else root, v - 8)
        elif pat == "lofi":
            nxt = self.degree_pitch(next_deg, p["oct"])
            self.add(ch, t0, 5 * T16, root, v)
            self.add(ch, t0 + 6 * T16 + self.swing(6), 3 * T16, root, v - 12)
            self.add(ch, t0 + 10 * T16 + self.swing(10), 3 * T16, fifth - 12 if fifth - 12 > 28 else fifth, v - 10)
            self.add(ch, t0 + 14 * T16 + self.swing(14), 2 * T16, nxt - 1 if self.rng.random() < 0.5 else nxt + 2, v - 18)
        elif pat == "eighths":
            for st in range(0, 16, 2):
                self.add(ch, t0 + st * T16, 2 * T16 - 40, root, v - (0 if st % 8 == 0 else 12))
        elif pat == "bounce":
            for st in range(0, 16, 2):
                self.add(ch, t0 + st * T16, 2 * T16 - 50, root + (12 if (st // 2) % 2 else 0), v - (0 if st % 4 == 0 else 10))
        elif pat == "pizz":
            for st, n in ((0, root), (4, fifth - 12 if fifth - 12 >= 30 else fifth), (8, root), (12, fifth - 12 if fifth - 12 >= 30 else fifth)):
                self.add(ch, t0 + st * T16, T16 * 1.2, n, v - (0 if st % 8 == 0 else 10))
        elif pat == "808":
            if bar % self.bpc == 0:
                hits = [0, 7, 10] if self.rng.random() < 0.6 else [0, 10]
            else:
                hits = [0, 6, 11]
            for j, st in enumerate(hits):
                ln = (hits[j + 1] if j + 1 < len(hits) else 16) - st
                self.add(ch, t0 + st * T16, ln * T16 - 20, root if j < 2 else root + 12 * (self.rng.random() < 0.3), v)

    def part_timp(self, ch, p, bar, t0, deg, fill, final):
        root = self.degree_pitch(deg, p["oct"])
        self.add(ch, t0, 4 * T16, root, p["vel"])
        if not final:
            self.add(ch, t0 + 8 * T16, 3 * T16, root, p["vel"] - 20)
            if fill:
                for st in range(12, 16):
                    self.add(ch, t0 + st * T16, T16, root, p["vel"] - 30 + (st - 12) * 8)

    def make_motif(self, density):
        """2-bar rhythm (step, len) + contour (scale steps)."""
        steps = []
        for st in range(0, 32, 2):
            pr = density * (1.5 if st % 8 == 0 else (1.0 if st % 4 == 0 else 0.7))
            if self.rng.random() < pr:
                steps.append(st)
                if self.rng.random() < density * 0.3 and st + 1 < 32:
                    steps.append(st + 1)
        if not steps or steps[0] != 0:
            steps.insert(0, 0)
        steps = sorted(set(steps))
        rhythm = [(s, min(6, (steps[i + 1] if i + 1 < len(steps) else 32) - s)) for i, s in enumerate(steps)]
        contour = [int(self.rng.choice([-2, -1, -1, 1, 1, 2, 0, 3, -3])) for _ in rhythm]
        return rhythm, contour

    def realize(self, ch, p, motif, bars_chords, t0, final_note=False):
        rhythm, contour = motif
        pent = [0, 1, 2, 4, 5] if self.scale[2] == 4 else [0, 2, 3, 4, 6]
        grid = sorted({self.degree_pitch(d + 7 * o, p["oct"] - 1) for o in range(3) for d in pent})
        center = 12 * (p["oct"] + 1) + 3  # fixed register (oct 5 -> ~D#5), independent of key root
        grid = [g for g in grid if center - 8 <= g <= center + 10]
        cur = min(range(len(grid)), key=lambda i: abs(grid[i] - center))
        for j, ((st, ln), dlt) in enumerate(zip(rhythm, contour)):
            bar_i = st // 16
            deg = bars_chords[min(bar_i, len(bars_chords) - 1)]
            ctones = set(n % 12 for n in self.chord(deg, 4, sev=False))
            cur = int(np.clip(cur + dlt, 0, len(grid) - 1))
            if abs(grid[cur] - center) > 7 and self.rng.random() < 0.5:
                cur += -1 if grid[cur] > center else 1
            note = grid[cur]
            if st % 8 == 0:  # strong beat -> nearest chord tone
                cands = [g for g in grid if g % 12 in ctones] or grid
                note = min(cands, key=lambda g: abs(g - note))
                cur = grid.index(note) if note in grid else cur
            last = j == len(rhythm) - 1
            if last and final_note:
                tonics = [g for g in grid if g % 12 == self.root % 12] or grid
                note = min(tonics, key=lambda g: abs(g - note))
            dur = ln * T16 * p.get("legato", 0.8)
            self.add(ch, t0 + st * T16 + self.swing(st % 16), max(T16 * 0.6, dur), note, p["vel"] - (0 if st % 8 == 0 else 8))

    def drums(self, bar, t0, groove, fill, crash, final, intro, energy=1.0):
        ch = 9
        if final:
            self.add(ch, t0, T16, 36, 110)
            self.add(ch, t0, T16 * 8, 49, 100)
            return
        g = dict(GROOVES[groove])
        if intro:
            g = {k: v for k, v in g.items() if k in (42, 70, 54, 76, 77, 37)} or {}
        if fill and not intro:
            for k, v in FILLS.get(groove, FILLS["default"]).items():
                base = g.get(k, "." * 16)
                g[k] = "".join(f if f != "." else b for f, b in zip(v, base))
        if groove == "trap" and not fill and self.rng.random() < 0.35:
            h = list(g[42])
            for st in self.rng.choice(range(16), 2, replace=False):
                if h[st] != ".":
                    h[st] = "r"
            g[42] = "".join(h)
        for note, patt in g.items():
            for st, c in enumerate(patt):
                if c == ".":
                    continue
                vel = {"X": 118, "x": 96, "o": 62, "r": 70}[c] * energy
                tk = t0 + st * T16 + self.swing(st)
                if c == "r":
                    for k in range(2 if groove != "trap" else 3):
                        self.add(ch, tk + k * T16 // (2 if groove != "trap" else 3), T16 // 3, note, vel - 6 * k)
                else:
                    self.add(ch, tk, T16, note, vel)
        if crash:
            self.add(ch, t0, T16 * 8, 49, 92)

    # ---------------- arrangement
    def compose(self, bars: int):
        bars = max(2, bars)
        intro = 2 if bars >= 10 else (1 if bars >= 5 else 0)
        st = self.st
        lead_p = next((p for p in st["parts"] if p["role"] == "lead"), None)
        motifA = self.make_motif(lead_p["density"]) if lead_p else None
        motifB = self.make_motif(lead_p["density"]) if lead_p else None
        prev = {}
        chans = {}
        for i, p in enumerate(st["parts"]):
            chans[i] = i if i < 9 else i + 1
        for bar in range(bars):
            final = bar == bars - 1
            t0 = bar * BAR
            ci = (bar // self.bpc) % len(self.prog)
            deg = 0 if final else self.prog[ci]
            ndeg = self.prog[((bar + 1) // self.bpc) % len(self.prog)]
            rel = bar - intro
            fill = (not final) and (bar == bars - 2 or (rel >= 0 and rel % 8 == 7))
            crash = rel >= 0 and rel % 8 == 0 and bar > 0
            for i, p in enumerate(st["parts"]):
                ch = chans[i]
                if bar < p.get("enter", 0):
                    continue
                role = p["role"]
                if role in ("chords", "pad", "arp"):
                    if role == "arp" and (bar < intro or final):
                        continue
                    prev[i] = self.part_chords(ch, p, bar, t0, deg, prev.get(i), final)
                elif role == "bass":
                    if bar < intro and bars > 6:
                        continue
                    self.part_bass(ch, p, bar, t0, deg, ndeg, final)
                elif role == "timp":
                    if bar >= intro:
                        self.part_timp(ch, p, bar, t0, deg, fill, final)
                elif role == "lead":
                    if bar < intro or rel % 16 >= 12 and not final:
                        continue
                    if final:
                        tonic = self.degree_pitch(0, p["oct"])
                        self.add(ch, t0, BAR - 60, tonic, p["vel"])
                        continue
                    if rel % 2 == 0:
                        phrase = (rel // 2) % 4  # A A' B A''
                        motif = motifB if phrase == 2 else motifA
                        chords2 = [deg, self.prog[((bar + 1) // self.bpc) % len(self.prog)]]
                        end = (phrase == 3) or (bar + 2 >= bars - 1)
                        if bar + 1 >= bars - 1:  # only one bar left before final
                            r, c = motif
                            motif = ([(s, l) for s, l in r if s < 16], c)
                        self.realize(ch, p, motif, chords2, t0, final_note=end)
            if st.get("drums"):
                self.drums(bar, t0, st["drums"], fill, crash, final, bar < intro)
        return chans

    def write_midi(self, path, bars):
        chans = self.compose(bars)
        tracks = []
        tempo = int(60_000_000 / self.bpm)
        tracks.append([(0, bytes([0xFF, 0x51, 0x03]) + tempo.to_bytes(3, "big"))])
        progs = {chans[i]: p["prog"] for i, p in enumerate(self.st["parts"])}
        if self.st.get("drums"):
            progs[9] = self.st.get("kit", 0)
        end_tick = bars * BAR + TPB * 3
        for ch, prog in progs.items():
            ev = [(0, bytes([0xB0 | ch, 0, 0 if ch != 9 else 0])), (0, bytes([0xC0 | ch, prog])),
                  (0, bytes([0xB0 | ch, 91, 50 if ch != 9 else 30])), (0, bytes([0xB0 | ch, 7, 100]))]
            body = []
            for (tk, dur, n, v) in self.notes.get(ch, []):
                if not (0 <= n <= 127):
                    continue
                body.append((tk + dur, 0, bytes([0x80 | ch, n, 0])))
                body.append((tk, 1, bytes([0x90 | ch, n, v])))
            body.sort(key=lambda e: (e[0], e[1]))
            ev += [(t, b) for t, _, b in body]
            ev.append((end_tick, bytes([0xFF, 0x2F, 0x00])))
            tracks.append(ev)
        tracks[0].append((end_tick, bytes([0xFF, 0x2F, 0x00])))

        def vlq(n):
            out = [n & 0x7F]
            n >>= 7
            while n:
                out.append((n & 0x7F) | 0x80)
                n >>= 7
            return bytes(reversed(out))

        data = b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), TPB)
        for ev in tracks:
            ev.sort(key=lambda e: e[0])
            body, last = b"", 0
            for t, b in ev:
                body += vlq(max(0, t - last)) + b
                last = max(last, t)
            data += b"MTrk" + struct.pack(">I", len(body)) + body
        Path(path).write_bytes(data)


def soundfont():
    sf = ASSETS / "soundfonts" / "GeneralUser-GS.sf2"
    if sf.exists():
        return sf
    raise ReelError(f"soundfont missing: {sf}")


def _fft_shape(x, lo=None, hi=None):
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(x.shape[0], 1 / SR)[:, None]
    g = np.ones_like(f)
    if lo:
        g = g / np.sqrt(1 + (lo / np.maximum(f, 1)) ** 4)
    if hi:
        g = g / np.sqrt(1 + (f / hi) ** 2)
    return np.fft.irfft(X * g, x.shape[0], axis=0)


def post(x, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "lofi":
        x = _fft_shape(x, lo=60, hi=3400)
        n = x.shape[0]
        crackle = np.zeros(n)
        idx = rng.integers(0, n, n // 2500)
        crackle[idx] = rng.uniform(-1, 1, len(idx)) * rng.uniform(0.2, 1, len(idx))
        crackle = _fft_shape(crackle[:, None], lo=1500)[:, 0]
        hiss = _fft_shape(rng.standard_normal((n, 1)), lo=3000, hi=9000)[:, 0]
        m = np.max(np.abs(x)) or 1
        x = x / m
        x = x + (crackle * 0.12 + hiss * 0.004)[:, None]
        x = np.tanh(x * 1.2) / np.tanh(1.2)
    elif kind == "punch":
        m = np.max(np.abs(x)) or 1
        x = np.tanh(x / m * 1.6) / np.tanh(1.6)
    elif kind == "dark":
        x = _fft_shape(x, lo=40, hi=6000)
    elif kind == "soft":
        x = _fft_shape(x, lo=50, hi=9000)
    elif kind == "crush":
        m = np.max(np.abs(x)) or 1
        y = np.round(x / m * 24) / 24
        hold = 3
        y = np.repeat(y[::hold], hold, axis=0)[: x.shape[0]]
        x = 0.55 * x / m + 0.45 * y
    return x


def generate(style="lofi", duration=30.0, seed=0, bpm=None, key=None, scale=None, fit=True) -> Path:
    """Render a track of ~duration seconds (ends on a final chord at `duration` when fit)."""
    st = STYLES.get(style)
    if st is None:
        raise ReelError(f"unknown music style {style!r}. Options: {', '.join(STYLES)}")
    base_bpm = float(bpm or st["bpm"])
    bar_s = 240.0 / base_bpm
    bars = max(2, int(round(duration / bar_s)))
    if fit and not bpm:
        # nudge tempo (<= ±20%) so whole bars end exactly at `duration`; final chord lands on the end
        best = None
        for b in {max(2, int(duration / bar_s)), max(2, int(duration / bar_s) + 1)}:
            cand = b * 240.0 / duration
            r = abs(cand / base_bpm - 1)
            if r <= 0.20 and (best is None or r < best[0]):
                best = (r, b, cand)
        if best:
            _, bars, base_bpm = best
    key_ = sha("music6", style, round(duration, 2), seed, round(base_bpm, 3), key, scale)
    out = cache_dir("music") / f"{style}-{key_}.wav"
    if out.exists():
        return out
    comp = Composer(style, seed=seed, key=key, bpm=base_bpm, scale=scale)
    mid = out.with_suffix(".mid")
    comp.write_midi(mid, bars)
    raw = out.with_suffix(".raw.wav")
    run(["fluidsynth", "-ni", "-q", "-R", "1", "-C", "0", "-g", "0.45", "-r", str(SR), "-O", "float",
         "-T", "wav", "-F", raw, soundfont(), mid])
    x = load_audio(raw).astype(np.float64)
    raw.unlink(missing_ok=True)
    if st.get("post"):
        x = post(x, st["post"], seed)
    # trim trailing silence, short fade at the very end
    env = np.max(np.abs(x), axis=1)
    nz = np.where(env > 1e-3)[0]
    if len(nz):
        x = x[: nz[-1] + 1]
    fade = min(len(x), int(0.05 * SR))
    x[-fade:] *= np.linspace(1, 0, fade)[:, None]
    m = np.max(np.abs(x)) or 1
    x = x / m * 0.89
    save_wav(out, x, SR)
    # loudness-normalize so `volume` means the same for every style (target -16 LUFS)
    lufs = measure_lufs(out)
    if lufs > -60:
        x = soft_limit(x * 10 ** ((-16.0 - lufs) / 20))
        save_wav(out, x, SR)
    return out
