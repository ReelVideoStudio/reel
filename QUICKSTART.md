# Quickstart

From nothing to a finished 1080x1920 short in about 10 minutes (most of it is the one-time model download).

## 1. Requirements

Reel is developed and tested on **Linux** (x86-64). Other platforms are untested: 3D needs headless
OpenGL 4 through EGL, and `--gpu` encoding uses VAAPI.

- Python **3.12** and [uv](https://docs.astral.sh/uv/) (or plain `venv` + `pip`)
- `ffmpeg` (with ffprobe), `fluidsynth`, `fontconfig` (`fc-match`)
- an OpenGL 4 driver with EGL (Mesa is fine; without a GPU, Mesa's llvmpipe works, just slower)
- optional: `blender` (3D formats other than glb/gltf/obj/stl) and ImageMagick `magick` (HEIC/AVIF/PSD/JXL images)

```bash
# Arch / CachyOS / Manjaro
sudo pacman -S python ffmpeg fluidsynth fontconfig mesa            # + blender imagemagick (optional)
# Debian / Ubuntu
sudo apt install python3 ffmpeg fluidsynth fontconfig libegl1 libgl1-mesa-dri   # + blender imagemagick
# Fedora (ffmpeg from RPM Fusion)
sudo dnf install python3 ffmpeg fluidsynth fontconfig mesa-libEGL mesa-dri-drivers  # + blender ImageMagick
```

## 2. Install

```bash
git clone <this repo> reel && cd reel
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
# (without uv: python3.12 -m venv .venv && .venv/bin/pip install -e .)

mkdir -p ~/.local/bin && ln -s "$PWD/.venv/bin/reel" ~/.local/bin/reel   # put `reel` on PATH
reel doctor                                                              # checks tools, GPU, models
```

`reel doctor` should end with `all good`. Missing *optional* tools are fine.

## 3. Your first short

Keep projects outside the Reel folder. Paths inside a project are relative to the project file.

```bash
mkdir -p ~/shorts/venus && cd ~/shorts/venus
reel new venus.json -t quickstart     # copies a complete example project
reel plan venus.json                  # synthesizes the voice and prints every word with its time
reel preview venus.json -n 8 --safe   # contact sheet PNG of 8 frames -> open venus.preview.png
reel render venus.json --srt          # -> venus.mp4 (+ venus.srt closed captions)
```

The first `plan` downloads the voice model (~340 MB) and the word-timing model (~140 MB) into `models/`.
After that everything is cached in `~/.cache/reel`, so re-rendering after a layout tweak takes seconds.

`--safe` tints the parts of the frame the YouTube Shorts player UI covers. Keep text inside the box.

## 4. What's in the project

Open `venus.json` (the same file as [`examples/quickstart.json`](examples/quickstart.json)). The parts:

```jsonc
{
  "voice": {"voice": "am_michael", "speed": 1.08},     // `reel voices` lists all 54 voices
  "music": {"style": "chill", "seed": 2},              // generated; ducks under the voice automatically
  "captions": {"style": "bold", "y": "70%"},           // word-by-word burned-in captions
  "transition": "cube",                                // default transition between scenes
  "layers": [ ... ],                                   // global layers: watermark, progress bar
  "scenes": [                                          // play one after another
    {
      "say": "A day on Venus is longer than its whole year.",   // the scene lasts as long as this line
      "bg": {"radial": ["#3b1d0e", "#0b0503"]},
      "camera": {"punch": ["@longer"]},                // zoom hit when "longer" is spoken
      "layers": [
        {"type": "model", "model": "sphere", "color": "#E8B86D", "size": 520, "spin": 20},   // 3D
        {"type": "text3d", "text": "VENUS", "font": "Anton", "size": 170, "in": "tumble"},  // 3D text
        ...
      ],
      "sfx": [{"sfx": "boom", "at": "@longer"}]
    },
    ...
  ]
}
```

The core idea is **word cues**. Any time value can be `"@word"`: the moment that word is spoken. Run
`reel plan` to see every word and its timestamp. That's how visuals land exactly on the voiceover.

## 5. Next steps

- Change the script (`say`), run `plan` → `preview` → `render` again.
- Other starting points: `reel new --list` (facts, dialogue, quiz, top3, edit, 3d, quickstart).
- Your own images or 3D models: `"src": "photo.heic"`, a URL, `"cutout": true` for background removal,
  `{"type": "model", "src": "thing.glb"}`; `reel import ... --preview` collects and checks assets.
- Real footage: `reel vertical clip.mp4 -o short.mp4 --captions --music chill`, or a project with
  `"video": {...}` scenes (`reel new x.json -t edit`).
- One-off audio: `reel voice "text" -v af_heart -o line.wav`, `reel music --style lofi -d 30 -o bed.wav`,
  `reel sfx whoosh -o w.wav`.
- Everything else: [REFERENCE.md](REFERENCE.md) (also `reel docs`).

## Using it with Claude Code

Reel was built to be driven by an AI agent. Install the bundled skill and Claude Code will use Reel
whenever you ask for a short, voiceover, captions, etc.:

```bash
mkdir -p ~/.claude/skills && cp -r integrations/claude-code/reel ~/.claude/skills/
```

## Troubleshooting

| problem | fix |
|---|---|
| `reel: command not found` | `~/.local/bin` isn't on your PATH, or run `.venv/bin/reel` directly |
| 3D layers error / black | check `reel doctor`'s OpenGL line; install Mesa EGL; pick a device with `REEL_GL_DEVICE=N` |
| `--gpu` fails | VAAPI needs a supported GPU + driver; set the node with `REEL_VAAPI_DEVICE=/dev/dri/renderD129` or drop `--gpu` |
| slow first render | first-run model downloads; later renders are cached. `--draft` renders at half resolution |
| models in another place | `REEL_MODELS=/path/to/models`; cache location: `REEL_CACHE=/path` |
| run the test suite | `tests/run.sh` (about 15 s once models are downloaded) |
