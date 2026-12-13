"""Word timestamps (faster-whisper) mapped onto the script, plus loudness envelopes for lip-sync."""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

import numpy as np

from .util import MODELS, cache_dir, file_sig, load_audio, log, sha

_whisper = None
WHISPER_MODEL = "base.en"


def get_whisper():
    global _whisper
    if _whisper is None:
        import os
        from faster_whisper import WhisperModel
        root = MODELS / "whisper"  # base.en (~140 MB) downloads here on first use
        _whisper = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8",
                                download_root=str(root), cpu_threads=min(8, os.cpu_count() or 4))
    return _whisper


def norm(w: str) -> str:
    return re.sub(r"[^\w']+", "", w.lower()).replace("'", "")


def transcribe_array(a16: np.ndarray, lang="en"):
    """a16: mono float32 @16k -> [{'w','start','end'}]"""
    m = get_whisper()
    segs, _ = m.transcribe(a16, word_timestamps=True, language=lang if lang else None,
                           beam_size=1, vad_filter=False, condition_on_previous_text=False)
    out = []
    for s in segs:
        for w in s.words or []:
            t = w.word.strip()
            if t:
                out.append({"w": t, "start": float(w.start), "end": float(w.end)})
    return out


def transcribe_file(path, start=0.0, dur=None, lang="en"):
    key = sha("tx1", file_sig(path), start, dur, lang, WHISPER_MODEL)
    cp = cache_dir("words") / f"{key}.json"
    if cp.exists():
        return json.loads(cp.read_text())
    a = load_audio(path, sr=16000, ch=1, start=start or None, dur=dur)[:, 0]
    words = transcribe_array(a, lang) if len(a) > 1600 else []
    cp.write_text(json.dumps(words))
    return words


def script_words(text: str):
    text = re.sub(r"\[pause[^\]]*\]", " ", text)
    return [w for w in text.split() if norm(w) or re.search(r"\w", w)]


def _voiced_span(a, sr):
    idx = np.where(np.abs(a) > 0.02)[0]
    if len(idx) == 0:
        return 0.0, len(a) / sr
    return idx[0] / sr, idx[-1] / sr


def proportional(words, t0, t1):
    weights = [max(1, len(norm(w))) + 1.5 for w in words]
    tot = sum(weights)
    out, t = [], t0
    for w, wt in zip(words, weights):
        d = (t1 - t0) * wt / tot
        out.append({"w": w, "start": t, "end": t + d * 0.92})
        t += d
    return out


def align_script(text: str, wav_path, lang="en-us"):
    """Return word timings (seconds, relative to the wav) for the script text."""
    words = script_words(text)
    key = sha("align3", text, file_sig(wav_path), WHISPER_MODEL)
    cp = cache_dir("words") / f"{key}.json"
    if cp.exists():
        return json.loads(cp.read_text())
    a = load_audio(wav_path, sr=16000, ch=1)[:, 0]
    dur = len(a) / 16000
    if not words:
        return []
    hyp = []
    if lang.startswith("en"):
        try:
            hyp = transcribe_array(a, "en")
        except Exception as e:  # whisper missing -> proportional fallback
            log(f"[reel] whisper alignment unavailable ({e}); using proportional timing")
    if not hyp:
        t0, t1 = _voiced_span(a, 16000)
        res = proportional(words, t0, t1)
    else:
        res = _merge(words, hyp, dur)
    cp.write_text(json.dumps(res))
    return res


def _merge(words, hyp, dur):
    sn = [norm(w) for w in words]
    hn = [norm(h["w"]) for h in hyp]
    sm = difflib.SequenceMatcher(a=sn, b=hn, autojunk=False)
    times = [None] * len(words)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            h = hyp[blk.b + k]
            times[blk.a + k] = (h["start"], h["end"])
    # opcodes replace: spread hyp span over script words (e.g. "3" vs "three")
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace" and j2 > j1:
            span = proportional(words[i1:i2], hyp[j1]["start"], hyp[j2 - 1]["end"])
            for k, s in enumerate(span):
                times[i1 + k] = (s["start"], s["end"])
    # interpolate the remaining gaps between anchors
    i = 0
    n = len(words)
    while i < n:
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < n and times[j] is None:
            j += 1
        left = times[i - 1][1] if i > 0 else (hyp[0]["start"] if hyp else 0.0)
        right = times[j][0] if j < n else max(left + 0.2 * (j - i), hyp[-1]["end"] if hyp else dur)
        right = max(right, left + 0.05 * (j - i))
        for k, s in enumerate(proportional(words[i:j], left, right)):
            times[i + k] = (s["start"], s["end"])
        i = j
    out = []
    last = 0.0
    for w, (s, e) in zip(words, times):
        s = max(s, last)
        e = max(e, s + 0.04)
        out.append({"w": w, "start": round(s, 3), "end": round(min(e, dur), 3)})
        last = s
    return out


def envelope(path, fps: float, start=0.0, dur=None) -> np.ndarray:
    """Per-frame mouth-openness 0..1 from audio loudness."""
    key = sha("env2", file_sig(path), fps, start, dur)
    cp = cache_dir("env") / f"{key}.npy"
    if cp.exists():
        return np.load(cp)
    sr = 16000
    a = load_audio(path, sr=sr, ch=1, start=start or None, dur=dur)[:, 0]
    hop = sr / fps
    n = int(len(a) / hop) + 1
    env = np.zeros(n, np.float32)
    win = int(hop * 1.5)
    for i in range(n):
        c = int(i * hop)
        seg = a[max(0, c - win // 2): c + win // 2]
        if len(seg):
            env[i] = np.sqrt(np.mean(seg * seg))
    ref = np.percentile(env[env > 1e-4], 90) if np.any(env > 1e-4) else 1.0
    env = np.clip((env / (ref + 1e-6) - 0.12) / 0.88, 0, 1)
    # light smoothing: fast attack, slower release
    out = np.zeros_like(env)
    v = 0.0
    for i, x in enumerate(env):
        v = x if x > v else v * 0.55 + x * 0.45
        out[i] = v
    np.save(cp, out)
    return out
