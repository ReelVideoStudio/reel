---
name: reel
description: Make YouTube Shorts / TikToks / Reels / vertical videos with the local `reel` CLI — AI voiceover (Kokoro TTS, 54 voices + voice FX), easy 2D animation (text, emoji, images/SVG, shapes, particles, a lip-synced cartoon character, camera moves, transitions), GPU 3D (3D text, spinning cubes/coins/gems, imported .glb/.obj/.stl/.fbx models, 3D emoji/photo cards, cube/flip transitions, perspective tilts), importing images of any format (HEIC, AVIF, PSD, animated GIF/WebP, URLs) with AI background removal and sticker outlines, photo slideshows, generated background music and sound effects, word-synced captions, and editing real footage (cut, jump-cut, vertical crop, concat, transcribe, text overlays, export). Use whenever the user wants a short-form video, voiceover, narration, TTS audio, animated or 3D explainer, meme/skit, quiz/top-list/facts video, slideshow, background music, SFX, captions/subtitles, or to cut/edit/convert a video to 9:16.
---

# reel — Shorts toolkit (CLI + JSON project files)

`reel` must be on PATH (see the repo's QUICKSTART.md). Full reference: `reel docs` (= REFERENCE.md in the
Reel repo) — read it before writing anything non-trivial. `reel doctor` checks the install.
Everything is local and fast (a 30 s animated short renders in ~6–10 s); voices/music are cached.

## Workflow

1. Write the script, then a project file (JSON/YAML). Start from a template:
   `reel new ./short.json -t facts` (`reel new --list`: quickstart, facts, dialogue, quiz, top3, edit, 3d).
2. `reel plan short.json` → scene times + every spoken word with its timestamp. Use these words as
   cues (`"start": "@hearts"`) so visuals hit exactly when the word is said.
3. `reel preview short.json -n 8 --safe` → PNG contact sheet. **Read the PNG and fix layout** (red tint =
   covered by the Shorts UI: keep text/characters inside the box; captions at y 45–72%).
   `--at 1.2,3.4` for exact moments.
4. `reel render short.json --srt` → `short.mp4` + `short.srt` (upload as YouTube closed captions) (1080x1920, H.264/AAC, -14 LUFS). `--draft` for a quick
   half-res pass, `--gpu` for VAAPI encode, `--from/--to` for a section.
5. `reel sheet short.mp4` to verify the final file; report the path to the user.

## Project skeleton

```json
{
  "voice": {"voice": "am_michael", "speed": 1.05},
  "music": {"style": "lofi", "seed": 1},
  "captions": {"style": "bold", "y": "55%"},
  "transition": "push-up",
  "layers": [{"type": "progress", "color": "#FFE600"}],
  "scenes": [
    {
      "say": "Did you know an octopus has three hearts?",
      "bg": {"pattern": "rays", "colors": ["#0f2a5a", "#143672"]},
      "camera": {"punch": ["@three"]},
      "layers": [
        {"type": "emoji", "char": "🐙", "size": 460, "y": "31%", "in": "pop", "loop": "float"},
        {"type": "text", "text": "3 HEARTS", "font": "Anton", "size": 130, "y": "44%", "start": "@three", "in": "pop", "stroke": 10}
      ],
      "sfx": [{"sfx": "pop", "at": "@three"}]
    }
  ]
}
```

- Scenes play in sequence; a scene lasts as long as its `say` (+0.35 s), its `video`, or `dur`.
- `say` can be a list of lines with `speaker`s; define voices once in `"cast"`; a `character` layer with
  the same `name` lip-syncs only on its lines.
- Layer types: `text counter emoji image video shape character particles progress model text3d`.
- Position `x`/`y` in px or `"50%"`; `in`/`out` presets (pop, slide-up, drop, type, speech, draw...),
  `loop` (float, wiggle, pulse, shake...), keyframes `[[t, value, ease]]` on x/y/scale/rot/opacity/color/mood...
- Footage: scene `"video": {"src": "raw.mp4", "trim": [3, 9.5], "fit": "blur", "transcribe": true}`
  (one scene per kept range = cutting; transcribe gives captions + `@word` cues from the clip).
- Global `layers` use absolute times and draw over all scenes (watermarks, progress bar, a narrator).

## 3D and images

- `{"type": "text3d", "text": "WOW", "font": "Anton", "size": 220, "color": "#FFE600", "side_color": "#b45309", "in": "tumble", "loop": "rock", "shadow": true}`
- `{"type": "model", "model": "coin", "size": 400, "spin": 120}` — built-ins: cube box sphere torus donut ring
  cylinder cone pyramid diamond gem capsule coin plane; `image` on a primitive = texture.
- `{"type": "model", "src": "duck.glb", "size": 600, "spin": 60}` — .glb/.gltf/.obj/.stl, and .fbx/.ply/.blend/.usd via
  Blender (auto). `{"type": "model", "emoji": "🔥", "size": 260}` and `{"type": "model", "image": "cat.png", "cutout": true, "depth": 30}` = thick 3D sticker.
- Any layer: `rx`/`ry` (deg, keyframable) tilt it in 3D (+rx = seen from above, +ry = seen from the right); 3D
  `in` presets `flip-y flip-x tumble hinge`, loops `turn rock tilt wobble`; scene `camera: {"ry": [[0,-10],["end",10]]}`;
  transitions `cube cube-up flip flip-up`.
- Images: `src` may be any format (HEIC, AVIF, PSD, TIFF, SVG...) or a URL; animated GIF/WebP/APNG play;
  `cutout: true` removes the background; `outline: 12` = white sticker border; `crop: [x,y,w,h]`.
- `reel import <files|folder|URL> -d assets [--cutout] [--outline 14] --preview` collects/converts assets and
  writes `import-preview.png` (look at it: cutouts, model orientation). `reel slideshow photos/ -o s.mp4 --music chill`.

## One-shot commands

- `reel voice "text" -v af_heart --fx robot -o line.wav` · `reel voices`
- `reel music --style epic -d 30 --seed 2 -o bed.wav` · `reel music --list` (lofi upbeat epic suspense funny chill hype happy sad retro rock)
- `reel sfx whoosh -o w.wav` · `reel sfx` lists 22 effects
- `reel cut in.mp4 -o out.mp4 --keep 0:03-0:10,12-15` · `reel jumpcut in.mp4 -o tight.mp4`
- `reel vertical in.mp4 -o v.mp4 --fit blur --captions --music chill` · `reel concat a.mp4 b.mp4 -o j.mp4 --transition fade`
- `reel transcribe in.mp4 --srt subs.srt` · `reel probe f` · `reel sheet video.mp4`
- `reel import a.heic b.gif model.fbx -d assets --preview` · `reel slideshow pics/ -o s.mp4 --dur 2.5 --music chill`

## Watermark

If the user has a channel watermark, add it as global layers (top-left, 60% opacity, y ≈ 150 px) — recipe in
REFERENCE.md "Watermark". Ask once for their handle/logo; remember it for later shorts.
Always render with `--srt` so there's a closed-caption file too (captions are also burned in by default).

## Rules of thumb

- Always `plan` → `preview` → look → fix → `render`. Don't render blind.
- Cue words come from the script text (`"@3"` works for "3"); a missing word errors with the spoken list.
- Hook in the first 1–2 s (big text + motion + sfx), keep shorts < 60 s, captions on, music ducked (automatic).
- Paths inside a project are relative to the project file (`reel:...` = Reel's bundled assets). Put user
  projects in their own folder, not inside the Reel repo. Code: the repo's `reel/*.py` (3D: three.py,
  images: images.py); tests: `tests/run.sh`.
- Facts in a short should be true: check anything you're not sure of before it goes into the script.
