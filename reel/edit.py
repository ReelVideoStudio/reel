"""Fast ffmpeg-based editing of existing footage: cut, jump-cut, probe, transcribe, contact sheets."""
from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .util import FF, ReelError, log, media_info, parse_ranges, run


def _venc(fast=True):
    return ["-c:v", "libx264", "-preset", "veryfast" if fast else "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart"]


def cut(inp, out, keep=None, remove=None, copy=False):
    info = media_info(inp)
    dur = info["duration"]
    if keep:
        ranges = [(a, b if b is not None else dur) for a, b in parse_ranges(keep)]
    elif remove:
        rem = sorted((a, b if b is not None else dur) for a, b in parse_ranges(remove))
        ranges, t = [], 0.0
        for a, b in rem:
            if a > t:
                ranges.append((t, a))
            t = max(t, b)
        if t < dur:
            ranges.append((t, dur))
    else:
        raise ReelError("cut needs --keep or --remove ranges")
    ranges = [(max(0, a), min(dur, b)) for a, b in ranges if b > a]
    if not ranges:
        raise ReelError("nothing left to keep")
    return _concat_ranges(inp, out, ranges, info, copy)


def _concat_ranges(inp, out, ranges, info, copy=False):
    if copy:
        if len(ranges) != 1:
            raise ReelError("--copy supports a single range (stream copy cuts on keyframes)")
        a, b = ranges[0]
        run(FF + ["-ss", f"{a:.3f}", "-i", inp, "-t", f"{b - a:.3f}", "-c", "copy", "-avoid_negative_ts", "1", out])
        return out
    parts, labels = [], []
    has_a = info["has_audio"]
    for i, (a, b) in enumerate(ranges):
        parts.append(f"[0:v]trim=start={a:.4f}:end={b:.4f},setpts=PTS-STARTPTS[v{i}]")
        labels.append(f"[v{i}]")
        if has_a:
            parts.append(f"[0:a]atrim=start={a:.4f}:end={b:.4f},asetpts=PTS-STARTPTS,"
                         f"afade=t=in:d=0.012,afade=t=out:st={max(0, b - a - 0.012):.4f}:d=0.012[a{i}]")
            labels.append(f"[a{i}]")
    n = len(ranges)
    parts.append("".join(labels) + f"concat=n={n}:v=1:a={1 if has_a else 0}[v]" + ("[a]" if has_a else ""))
    fc = ";".join(parts)
    cmd = FF + ["-i", inp, "-filter_complex", fc, "-map", "[v]"] + (["-map", "[a]"] if has_a else []) + _venc() + [out]
    run(cmd)
    kept = sum(b - a for a, b in ranges)
    log(f"[reel] {out}: kept {n} segment(s), {kept:.2f}s of {info['duration']:.2f}s")
    return out


def silences(inp, thresh_db=-35.0, min_silence=0.4):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-i", str(inp), "-vn", "-af",
                                 f"silencedetect=noise={thresh_db}dB:d={min_silence}", "-f", "null", "-"],
                       capture_output=True, text=True)
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", r.stderr)]
    out = []
    for i, s in enumerate(starts):
        e = ends[i] if i < len(ends) else None
        out.append((s, e))
    return out


def jumpcut(inp, out, thresh_db=-35.0, min_silence=0.4, pad=0.08):
    info = media_info(inp)
    if not info["has_audio"]:
        raise ReelError("jumpcut needs an audio track to find silences")
    dur = info["duration"]
    sil = silences(inp, thresh_db, min_silence)
    ranges, t = [], 0.0
    for s, e in sil:
        e = dur if e is None else e
        a, b = t, s + pad
        if b - a > 0.05:
            ranges.append((max(0, a), min(dur, b)))
        t = max(t, e - pad)
    if dur - t > 0.05:
        ranges.append((t, dur))
    if not ranges:
        raise ReelError("everything is silent at this threshold; try --thresh -45")
    log(f"[reel] jumpcut: removed {len(sil)} silence(s)")
    return _concat_ranges(inp, out, ranges, info)


def transcribe(inp, out_json=None, srt=None):
    from .align import transcribe_file
    words = transcribe_file(inp)
    if out_json:
        Path(out_json).write_text(json.dumps(words, indent=1))
    if srt:
        lines, chunk, idx = [], [], 1

        def ts(t):
            h, r = divmod(t, 3600)
            m, s = divmod(r, 60)
            return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"

        for i, w in enumerate(words):
            chunk.append(w)
            if len(chunk) >= 6 or re.search(r"[.!?]$", w["w"]) or i == len(words) - 1:
                lines.append(f"{idx}\n{ts(chunk[0]['start'])} --> {ts(chunk[-1]['end'])}\n{' '.join(x['w'] for x in chunk)}\n")
                idx += 1
                chunk = []
        Path(srt).write_text("\n".join(lines))
    return words


def video_sheet(inp, out, n=12, cols=4):
    import skia
    from .render import contact_sheet
    info = media_info(inp)
    dur = info["duration"]
    times = [dur * (i + 0.5) / n for i in range(n)]
    w = 360
    h = int(w * info["height"] / max(1, info["width"])) // 2 * 2 if info["width"] else 640
    ims = []
    for t in times:
        r = run(FF + ["-ss", f"{t:.3f}", "-i", inp, "-frames:v", "1", "-vf", f"scale={w}:{h}", "-f", "rawvideo",
                      "-pix_fmt", "rgba", "-"])
        a = np.frombuffer(r.stdout, np.uint8)
        if len(a) < w * h * 4:
            continue
        ims.append(skia.Image.fromarray(a[: w * h * 4].reshape(h, w, 4).copy(), colorType=skia.kRGBA_8888_ColorType))
    if not ims:
        raise ReelError("could not extract frames")
    return contact_sheet(ims, [f"{t:.2f}s" for t in times[:len(ims)]], out, cols)
