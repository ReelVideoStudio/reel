<p align="center"><img src="assets/brand/reel-icon-dark.svg" width="96" alt="Reel"></p>

# Reel

A fast, local, command-line toolkit for making YouTube Shorts / TikToks / Reels, built to be driven by
an AI coding agent (a Claude Code skill is included) but just as usable by hand.

You describe a short in a JSON/YAML project file; Reel does the voice, animation, captions, music and
export, all on your machine. No API keys, no accounts, no cloud.

- **AI voices**: Kokoro-82M (ONNX, CPU, ~8x realtime), 54 voices, blends, voice effects (robot, deep, radio...)
- **Multiple voices per video**: a `cast` of speakers (narrator + characters), `name: line` script shorthand,
  per-speaker caption colors and name tags, lip-sync that follows whoever is talking (2D characters, images, 3D models)
- **2D animation**: text, emoji, images/SVG, video, shapes, particles, a lip-synced cartoon character,
  keyframes and ~45 animation presets, camera moves, 16 transitions
- **3D**: GPU-rendered primitives, imported models (glTF/OBJ/STL, FBX/PLY/USD/.blend via Blender), extruded
  3D text / emoji / photo cards, toon and metallic shading, perspective tilt of any layer, cube/flip transitions
- **Images**: any format or URL (incl. HEIC/AVIF/PSD), animated GIF/WebP/APNG, local AI background removal,
  sticker outlines; `reel import` and `reel slideshow`
- **Music & SFX**: seeded procedural composer (11 styles, FluidSynth + GeneralUser GS), 22 synthesized
  sound effects, automatic ducking under speech
- **Captions**: word-level timing, 6 caption styles, `@word` cues that sync any visual to the voiceover
- **Editing**: cut, jump-cut silences, vertical crop, concat, transcribe, overlays on real footage
- **Export**: 1080x1920 H.264/AAC at -14 LUFS, parallel rendering (~100+ fps for animated shorts), optional VAAPI

```bash
reel new venus.json -t quickstart && reel preview venus.json --safe && reel render venus.json --srt
```

**Start here: [QUICKSTART.md](QUICKSTART.md)** (install + first short). Full format and CLI reference:
[REFERENCE.md](REFERENCE.md) (also `reel docs`). Tests: `tests/run.sh`.

Platform: Linux (tested). Needs Python 3.12, ffmpeg, fluidsynth, fontconfig and an OpenGL 4/EGL driver;
optional Blender and ImageMagick. Models download on first use (~480 MB, plus ~175 MB if you use background
removal); see [models/README.md](models/README.md).

## License

Reel is MIT licensed (see [LICENSE](LICENSE)). Bundled fonts (OFL / Apache 2.0) and the GeneralUser GS
SoundFont keep their own licenses, and so do the models downloaded at runtime: see [THIRD_PARTY.md](THIRD_PARTY.md).
Content you make with Reel is yours; if you add your own music, images or footage, their licenses apply.
