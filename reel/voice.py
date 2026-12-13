"""AI voices: local Kokoro-82M (ONNX) TTS + ffmpeg voice effects, cached."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np

from .util import FF, MODELS, ReelError, cache_dir, log, run, save_wav, sha

KOKORO_SR = 24000
_kokoro = None

# Hand-written notes for the English voices (Kokoro v1.0). Other languages work too.
VOICE_NOTES = {
    "af_heart": "US female, warm & natural (best overall)",
    "af_bella": "US female, energetic, expressive",
    "af_nicole": "US female, soft/breathy ASMR-ish",
    "af_sarah": "US female, clear, neutral",
    "af_sky": "US female, light, young",
    "af_nova": "US female, bright narrator",
    "af_alloy": "US female, even, calm",
    "af_aoede": "US female, smooth",
    "af_jessica": "US female, casual",
    "af_kore": "US female, confident",
    "af_river": "US female, relaxed",
    "am_adam": "US male, deep-ish narrator",
    "am_michael": "US male, warm, natural (best US male)",
    "am_fenrir": "US male, strong, punchy",
    "am_onyx": "US male, deep, serious",
    "am_puck": "US male, playful, upbeat",
    "am_echo": "US male, soft",
    "am_eric": "US male, plain",
    "am_liam": "US male, young",
    "am_santa": "US male, jolly old man",
    "bf_emma": "UK female, polished (best UK)",
    "bf_isabella": "UK female, warm",
    "bf_alice": "UK female, crisp",
    "bf_lily": "UK female, soft",
    "bm_george": "UK male, documentary narrator",
    "bm_fable": "UK male, storyteller",
    "bm_lewis": "UK male, deep",
    "bm_daniel": "UK male, calm",
}
LANG_BY_PREFIX = {"a": "en-us", "b": "en-gb", "e": "es", "f": "fr-fr", "h": "hi", "i": "it",
                  "j": "ja", "p": "pt-br", "z": "cmn"}

# Voice effects (ffmpeg audio filter chains). Chain several with a list or "deep+echo".
FX = {
    "deep": "rubberband=pitch=0.82",
    "giant": "rubberband=pitch=0.66,aecho=0.8:0.5:35:0.25",
    "demon": "rubberband=pitch=0.6,aecho=0.8:0.7:50|90:0.4|0.3,volume=1.4",
    "chipmunk": "rubberband=pitch=1.6",
    "kid": "rubberband=pitch=1.3:formant=preserved",
    "old": "vibrato=f=5:d=0.12,rubberband=pitch=0.94",
    "robot": "afftfilt=real='hypot(re,im)*sin(0)':imag='hypot(re,im)*cos(0)':win_size=512:overlap=0.75,volume=1.6",
    "alien": "vibrato=f=9:d=0.35,rubberband=pitch=1.25",
    "radio": "highpass=f=350,lowpass=f=3400,acompressor=threshold=-20dB:ratio=6,volume=1.6",
    "phone": "highpass=f=500,lowpass=f=2700,acrusher=bits=10:mode=log:aa=1,volume=1.5",
    "megaphone": "highpass=f=700,lowpass=f=3800,acompressor=threshold=-25dB:ratio=10,acrusher=bits=6:mode=log:aa=1:mix=0.3,volume=1.8",
    "echo": "aecho=0.8:0.6:180|360:0.35|0.18",
    "reverb": "aecho=0.8:0.85:43|71|113|157:0.35|0.28|0.2|0.14",
    "cave": "aecho=0.8:0.9:90|170|260:0.5|0.35|0.25",
    "whisper": "highpass=f=900,afftfilt=real='hypot(re,im)*cos((random(0)*2-1)*2*3.14)':imag='hypot(re,im)*sin((random(1)*2-1)*2*3.14)':win_size=128:overlap=0.8,volume=2",
}


def model_paths():
    for d in (MODELS / "kokoro",):
        m, v = d / "kokoro-v1.0.onnx", d / "voices-v1.0.bin"
        if m.exists() and v.exists():
            return m, v
    d = MODELS / "kokoro"
    d.mkdir(parents=True, exist_ok=True)
    base = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
    for f in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
        log(f"[reel] downloading {f} (one time)...")
        run(["curl", "-sfL", "-o", d / f, base + f])
    return d / "kokoro-v1.0.onnx", d / "voices-v1.0.bin"


def get_kokoro():
    global _kokoro
    if _kokoro is None:
        import os
        os.environ.setdefault("ONNX_DISABLE_WARNINGS", "1")
        from kokoro_onnx import Kokoro
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        m, v = model_paths()
        _kokoro = Kokoro(str(m), str(v))
    return _kokoro


def list_voices():
    k = get_kokoro()
    return sorted(k.get_voices())


def _voice_style(k, voice: str):
    """'af_heart' or blend 'af_heart:60,am_adam:40' -> name or style array."""
    if "," not in voice and ":" not in voice:
        if voice not in k.get_voices():
            raise ReelError(f"unknown voice {voice!r}. Run `reel voices` for the list.")
        return voice
    parts = []
    for p in voice.split(","):
        name, _, w = p.partition(":")
        name = name.strip()
        if name not in k.get_voices():
            raise ReelError(f"unknown voice {name!r} in blend {voice!r}")
        parts.append((name, float(w or 1)))
    tot = sum(w for _, w in parts)
    return sum(k.get_voice_style(n) * (w / tot) for n, w in parts)


def _trim(a: np.ndarray, sr: int, thresh=0.012, margin=0.04):
    idx = np.where(np.abs(a) > thresh)[0]
    if len(idx) == 0:
        return a
    s = max(0, idx[0] - int(margin * sr))
    e = min(len(a), idx[-1] + int(margin * 1.5 * sr))
    return a[s:e]


def fx_chain(fx) -> str | None:
    if not fx:
        return None
    items = fx if isinstance(fx, list) else re.split(r"[+,]", str(fx))
    out = []
    for it in items:
        it = str(it).strip()
        if not it:
            continue
        if it.startswith("pitch:"):
            out.append(f"rubberband=pitch={float(it[6:])}")
        elif it.startswith("af:"):  # raw ffmpeg filter escape hatch
            out.append(it[3:])
        elif it in FX:
            out.append(FX[it])
        else:
            raise ReelError(f"unknown voice fx {it!r}. Options: {', '.join(FX)}, pitch:<x>, af:<ffmpeg filter>")
    return ",".join(out)


def synth(text: str, voice="af_heart", speed=1.0, lang=None, fx=None) -> Path:
    """Synthesize speech -> cached wav path (24 kHz mono). Supports [pause 0.5] markers."""
    text = (text or "").strip()
    if not text:
        raise ReelError("empty voice line")
    lang = lang or LANG_BY_PREFIX.get(voice[:1], "en-us")
    chain = fx_chain(fx)
    key = sha("tts2", text, voice, round(float(speed), 3), lang, chain)
    out = cache_dir("voice") / f"{key}.wav"
    if out.exists():
        return out
    k = get_kokoro()
    style = _voice_style(k, voice)
    pieces = re.split(r"\[pause\s*([0-9.]+)?\s*s?\]", text)
    audio = []
    for i, piece in enumerate(pieces):
        if i % 2 == 1:  # pause duration capture
            audio.append(np.zeros(int(float(piece or 0.5) * KOKORO_SR), np.float32))
            continue
        piece = piece.strip()
        if not piece:
            continue
        samples, sr = k.create(piece, voice=style, speed=float(speed), lang=lang)
        audio.append(_trim(np.asarray(samples, np.float32), sr))
    a = np.concatenate(audio) if audio else np.zeros(KOKORO_SR // 2, np.float32)
    peak = float(np.max(np.abs(a))) or 1.0
    a = a * min(1.0, 0.95 / peak)
    if chain:
        tmp = out.with_suffix(".raw.wav")
        save_wav(tmp, a, KOKORO_SR)
        run(FF + ["-i", tmp, "-af", chain + ",alimiter=limit=0.95", "-ar", KOKORO_SR, "-ac", 1, out])
        tmp.unlink()
    else:
        save_wav(out, a, KOKORO_SR)
    return out


def speak_cli(text, voice, speed, fx, out, lang=None):
    p = synth(text, voice, speed, lang, fx)
    out = Path(out)
    if out.suffix.lower() == ".wav":
        shutil.copy(p, out)
    else:
        run(FF + ["-i", p, out])
    return out
