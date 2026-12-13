# models/

Downloaded automatically the first time a feature needs them (not committed to git):

- `kokoro/` — Kokoro-82M TTS (`kokoro-v1.0.onnx` + `voices-v1.0.bin`, ~340 MB), first `reel voice` / project with `say`
- `whisper/` — faster-whisper `base.en` (~140 MB), first word-timing alignment or `reel transcribe`
- `cutout/` — ISNet background removal (~175 MB), first `cutout: true` / `reel import --cutout`

Set `REEL_MODELS=/some/dir` to keep them elsewhere (e.g. shared between installs).
