# reel — reference

`reel` makes YouTube Shorts from a **project file** (JSON or YAML): AI voices (Kokoro, local),
procedural 2D animation (skia), GPU 3D (primitives, imported models, extruded 3D text/emoji/images),
imported images of any format (HEIC, GIF, URLs, background removal), generated music + SFX, auto
word-synced captions, and editing of real footage. Output: 1080x1920 H.264/AAC mp4, loudness-normalized to -14 LUFS (YouTube's target).

Everything runs locally and is cached (`~/.cache/reel`): re-rendering after a layout tweak does not
re-synthesize voices or music.

## Workflow (do it in this order)

```bash
reel new my.json -t facts          # start from a template (reel new --list)
reel plan my.json                  # resolved timeline: scene times + every spoken word with its time
reel preview my.json -n 8 --safe   # contact sheet PNG -> LOOK AT IT (Read tool); --at 1.2,3.5 for exact times
reel render my.json                # -> my.mp4 (prints path). --draft = half-res & fastest
reel sheet my.mp4                  # contact sheet of the finished video to verify
```

`plan` is cheap after the first run (voices cached). Use it to pick word cues (`"start": "@word"`).
`--safe` tints the areas covered by the Shorts player UI (top 7%, bottom 20%, right-side buttons):
keep text, faces and characters inside the red box.

## CLI

| command | what |
|---|---|
| `reel render P [-o out.mp4] [--draft] [--high] [--gpu] [--from T --to T] [--workers N] [--srt]` | render project (`--srt` also writes YouTube closed-caption file) |
| `reel preview P [-n 8 \| --at t1,t2] [--safe] [--full] [-o x.png]` | frames -> contact sheet PNG |
| `reel plan P [--json] [--srt x.srt]` | timeline, word timings, sfx times; `--srt` writes subtitles only |
| `reel new P -t TEMPLATE` / `reel new --list` | templates: quickstart, facts, dialogue, quiz, top3, edit, 3d |
| `reel voice "text" -v am_michael [-s 1.1] [--fx robot] -o x.wav` | TTS to file (`-` reads stdin) |
| `reel voices` | voice list + effects |
| `reel music --style lofi -d 30 [--seed 2] [--bpm 90] [--key D] -o m.wav` / `--list` | music |
| `reel sfx NAME [--pitch 1.2] [--dur 2] -o x.wav` / `reel sfx` | sound effects |
| `reel cut IN -o OUT --keep 0:03-0:10,12-15.5` / `--remove 4-6,20-` / `--copy` | frame-accurate cuts (keeps source format) |
| `reel jumpcut IN -o OUT [--thresh -35] [--min 0.4] [--pad 0.08]` | remove silences |
| `reel vertical IN -o OUT [--fit blur\|cover\|contain] [--captions [style]] [--music style]` | any video -> 1080x1920 |
| `reel concat A B C -o OUT [--transition fade] [--fit blur] [--captions] [--music style] [--dur 3]` | join clips **and images** vertically (images = `--dur` s Ken Burns scenes) |
| `reel slideshow PHOTOS... -o OUT [--dur 3] [--transition fade] [--fit blur] [--zoom 1.12] [--music style]` | photos/GIFs (files, folders, globs, URLs) -> vertical slideshow |
| `reel import SRC... [-d DIR] [--cutout] [--outline PX] [--max 2160] [--name N] [--preview]` | copy/convert images, GIFs and 3D models into a folder (below) and print ready-to-paste layers |
| `reel transcribe IN [-o words.json] [--srt x.srt]` | word timestamps |
| `reel sheet VIDEO [-n 12] [-o x.png]`, `reel probe FILE` | inspect media |
| `reel fonts`, `reel docs`, `reel doctor`, `reel clean-cache` | misc (`doctor` also checks the 3D GPU, Blender, ImageMagick) |

Speed (example: 12-core desktop CPU + midrange AMD GPU): ~100–170 fps for animation-only shorts (a 30 s short
≈ 6–10 s), ~80+ fps with a few 3D layers, ~60–80 fps with video footage. `--gpu` (VAAPI hardware encoding) helps
most for footage-heavy renders; the render node is picked automatically (most VRAM) or set with
`REEL_VAAPI_DEVICE=/dev/dri/renderD128`.

## Project file

```json
{
  "size": [1080, 1920], "fps": 30,
  "voice": {"voice": "am_michael", "speed": 1.05},
  "cast": {"bob": {"voice": "am_puck"}, "amy": {"voice": "bf_emma", "fx": "echo"}},
  "music": {"style": "lofi", "seed": 3},
  "captions": {"style": "bold", "y": "55%"},
  "transition": "push-up",
  "layers": [ ...global layers, absolute times... ],
  "scenes": [ {"say": "...", "bg": ..., "layers": [...], "sfx": [...]}, ... ],
  "audio": [ {"sfx": "boom", "at": 3.2}, {"src": "song.mp3", "at": 0, "volume": 0.5} ]
}
```

Top-level keys:

| key | default | notes |
|---|---|---|
| `size` | `[1080,1920]` | all coordinates below are in this design space |
| `fps` | 30 | |
| `bg` | `"#101014"` | default scene background |
| `voice` | `af_heart` | `"name"` or `{voice, speed, fx, lang, volume}` |
| `cast` | — | `{speaker: voice-config}`; lines with that `speaker` use it, and the character `name`d the same lip-syncs to them. A voice-config may also hold `caption` (that speaker's caption look, see Multiple voices) |
| `music` | none | style name, file path, `{style, seed, bpm, key, scale, volume, duck, fade_in, fade_out}` or `{src, start, volume, loop, duck}`. Volume defaults 0.22 with voice / 0.6 without; `duck` (auto when voice) lowers music under speech |
| `captions` | on when there is speech | `false`, style name, or object (below) |
| `transition` | `none` | default transition into every scene: name or `{type, dur, ease, sfx}` |
| `lead` / `gap` / `pad` | 0.12 / 0.18 / 0.35 | s before first line / between lines / after last line of each scene |
| `duration` | auto | force total length (useful for scene-less projects) |
| `audio` | — | extra audio cues `{sfx \| src, at, volume, pitch, dur, start, fade_in, fade_out}` (global times/cues) |

### Scenes (play one after another)

| key | notes |
|---|---|
| `say` | `"text"` or list of lines: `"text"` / `{text, speaker, voice, speed, fx, volume, gap, delay}`. `[pause 0.8]` inside text inserts silence. Script shorthand: `"bob: Hi!\namy: Hey."` = one line per `cast` name (see Multiple voices) |
| `speaker`, `voice` | defaults for this scene's lines |
| `dur` | fixed duration. Otherwise = voice length + `pad`, or video length, or 3 s |
| `min_dur`, `pad`, `lead`, `gap` | per-scene overrides |
| `bg` | background (below) |
| `video` | footage as background: `"clip.mp4"` or `{src, trim: [in, out], fit: cover\|contain\|blur\|stretch, volume, mute, speed, loop, transcribe}`. `blur` = vertical frame with blurred fill (for landscape clips). `transcribe: true` = captions + `@word` cues from the clip's own speech. Clip audio volume defaults 1.0 (0.25 if the scene also has `say`) |
| `dim` | 0..1 darken everything below layers (readability over footage) |
| `camera` | `{zoom, x, y, rot, shake, rx, ry, punch: ["@word", 2.5], punch_amount: 0.08}`. Each of zoom/x/y/rot/shake/rx/ry is a number or keyframes. `punch` = quick zoom-in hit at those cues. `rx`/`ry` tilt the whole scene in 3D perspective (degrees, e.g. `"ry": [[0, -10], ["end", 10]]` = slow 3D pan); it auto-zooms so the frame stays filled (`cover: false` to disable) |
| `layers` | layers; times are relative to the scene start |
| `sfx` | `["pop"]` or `[{sfx, at, volume, pitch, dur}]`; `at` accepts cues |
| `transition` | transition INTO this scene (overrides the default) |
| `captions` | `false` hides captions for this scene |

### Backgrounds (`bg`)

- color: `"#1e293b"`, `"#ff000080"`, `"navy"`, `[r,g,b]`
- `{"gradient": ["#3a0ca3", "#7209b7"], "angle": 160, "spin": 0}` (angle in degrees; `spin` deg/s animates it)
- `{"radial": ["#00b4d8", "#03045e"], "center": ["50%", "35%"], "radius": "75%"}`
- `{"image": "photo.jpg", "zoom": [1.0, 1.15], "pan": [dx, dy], "blur": 0, "fit": "cover"}` (Ken Burns over the scene).
  Any image format or URL, animated GIF/WebP too (`speed`). `fit`: `cover`, `contain`, or `blur` (whole picture
  over a blurred copy of itself: best for landscape photos in 9:16). `crop: [x, y, w, h]`.
- `{"pattern": "rays"|"stripes"|"dots"|"grid"|"checker", "colors": [a, b], "speed": 1, "size": .., "angle": .., "count": ..}`
- any bg object also takes `"dim": 0.3` and `"vignette": true|0.6`

Static gradients/vignettes are rendered once and cached (fast); `spin` gradients are drawn each frame.

### Layers — common keys

| key | notes |
|---|---|
| `type` | `text`, `counter`, `emoji`, `image`, `video`, `shape`, `character`, `particles`, `progress`, `model` (3D), `text3d` |
| `start`, `end` / `dur` / `until` | time cues (below). Default: whole scene (global layers: whole video) |
| `x`, `y` | px or `"50%"` (default center). `anchor`: `center`, `top`, `bottom`, `left`, `right`, `top-left`... |
| `scale`, `sx`, `sy`, `rot` (deg), `opacity`, `flip` | transform |
| `rx`, `ry` | 3D tilt in degrees (animatable). On flat layers = perspective around the anchor point (`perspective` px sets the camera distance); on 3D layers = rotates the model. **+rx = seen from above** (top comes toward you), **+ry = seen from the right** (right edge comes toward you) |
| `in`, `out` | entrance/exit preset: `"pop"` or `{type, dur, delay, ease, amount}` |
| `loop` | continuous motion: `"float"`, `["float","wiggle"]`, `{type, amp, speed, phase}` |
| `anim` | keyframes for any animatable prop: `{"x": [[0, 200], [1.5, 880, "outBack"]], "rot": [[0,0],[2,360]]}` |
| `shadow` | `true` or `{dx, dy, blur, color}` |
| `blur` | gaussian blur radius (animatable); `blend`: `add`, `screen`, `multiply`, `overlay` |

Draw order = list order (later = on top). Scene layers draw over the scene bg/video; global `layers`
draw over scenes; captions over everything; `progress` bars last.

**Time cues** (for `start`, `end`, `until`, `sfx.at`, keyframe times, `camera.punch`):
`2.5` (seconds from scene start; absolute for global layers) · `"1:02.5"` · `"@hearts"` (when that word
starts being spoken; case/punctuation-insensitive, uses the script spelling, so `"@3"` works for "3") ·
`"@hearts:end"` · `"@the#2"` (2nd occurrence) · `"@hearts+0.2"` / `"@hearts-0.1"` · `"w5"` (6th word of
the scene) · `"end"`, `"end-0.5"`, `"start+1"`. A cue to a word that isn't spoken is an error listing the
spoken words. Run `reel plan` to see all words with times.

**Keyframes**: `[[t, value, ease?], ...]`, t relative to the layer start (or a cue string). Works for
`x y scale sx sy rot opacity w h r size color fill stroke stroke_width radius angle blur mood look`
either directly (`"x": [[0,"20%"],[2,"80%"]]`) or inside `anim`. Numbers and colors interpolate;
strings like moods switch at the key time. Easings: `linear in out inOut inQuad outQuad inOutQuad
inCubic outCubic inOutCubic inSine outSine inOutSine inExpo outExpo inBack outBack inOutBack
outElastic outBounce inBounce step` (default `inOutCubic`).

**Entrance presets (`in`)**: `fade pop zoom grow elastic slide-up slide-down slide-left slide-right
fly-up fly-down fly-left fly-right drop rise spin flip stretch blur` + 3D `flip-y` (card flip), `flip-x`
(falls forward into place), `tumble` (spins in on two axes), `hinge` (swings down; use `anchor: top`) + text-only `type` (typewriter),
`words` (word by word), `speech` (each word appears exactly when it is spoken) + shapes `draw`
(stroke draws on), `wipe` (left-to-right reveal). `out` takes the same names (`slide-up` exits upward,
`drop` falls off-screen). Default durations ~0.4 s; `type`/`words` scale with text length.

**Loops**: `float bob wiggle sway swing pulse heartbeat breathe jelly spin shake blink orbit hover` + 3D
`turn` (continuous turntable), `rock` (turn left/right), `tilt` (nod), `wobble` (figure-eight) (each takes
`amp` and `speed`). 3D presets/loops work on every layer: flat layers tilt in perspective, 3D layers rotate.

### Layer types

**text** — `text`, `font` ("Poppins ExtraBold"), `size` 80, `color`, `stroke` (outline px), `stroke_color`,
`width` 940 (wrap px), `align` center|left|right, `line_height`, `tracking`, `upper`, `box` (background
pill color, or gradient object), `box_pad` `[x,y]`, `box_radius`, `highlight` (`["word", ...]` or
`{words, color}`), `highlight_color`, `glow` (color), `gradient` (`["#f00","#ff0"]` fill + `angle`).
Emoji and other scripts inside text fall back automatically.

**counter** — animated number: `from`, `to`, `count_dur` (default 80% of layer), `ease` (outCubic),
`decimals`, `round` (`ceil` for countdowns), `commas` true, `prefix`, `suffix` + all text styling keys.

**emoji** — `char` "🐙", `size` 300 (Noto Color Emoji; any emoji incl. ZWJ sequences).

**image** — `src`: a file **or URL** in any format (PNG JPG WebP SVG GIF BMP + HEIC AVIF TIFF PSD JXL via
ImageMagick; phone photos are auto-rotated by EXIF). **Animated GIF / WebP / APNG play** (`speed`, `play:
"once"`). `w`/`h` (one keeps aspect), `fit` cover|contain|stretch, `crop: [x, y, w, h]` (px or %),
`cutout: true` (AI background removal, local, cached), `outline: 12` + `outline_color` (sticker border around
the shape), `radius`, `border`, `border_color`, `talk: true|"speaker"` (squash-bounce with that voice),
`talk_src` (mouth-open image swapped in while speaking).

**video** — picture-in-picture: `src`, `trim: [in, out]`, `w`/`h`, `fit`, `radius`, `border`, `speed`,
`loop`, `volume` (default 0 = muted). (Full-frame footage: use the scene `video` key.)

**shape** — `shape`: `rect` (`w h radius`), `circle`/`ring` (`r`), `ellipse`, `triangle`, `star`
(`r`, `inner` 0.45, `points` 5), `polygon` (`sides`, `r`), `heart` (`w`), `line`/`arrow`/`path`
(`points: [[x,y],...]` relative to x,y; `head` size; `closed`). `fill` (color or
`{"gradient": [...], "angle": 90}`), `gradient` + `angle` shortcut, `stroke`, `stroke_width`, `dash`
`[on, off]`, `cap` round|butt. `in: "draw"` draws the outline on.

**character** — procedural talking mascot, lip-synced to the voice: `name` (matches `speaker`/`cast`
so it only talks on its own lines; otherwise talks on all speech), `talk` (true|false|"speaker"),
`style` blob|round|square|bean|ghost, `color`, `size` 520 (height px), `mood` happy|neutral|sad|angry|
surprised|excited|smug|scared (keyframable: `[[0,"happy"],["@oops","scared"]]`), `look`
left|right|up|down|center|[dx,dy], `hat` party|crown|cap|tophat (+`hat_color`), `glasses`, `wave`
(true|left|right), `arms`, `feet`, `cheeks`, `blink`, `outline`, `eye_color`, `seed`. Blinks and
breathes on its own.

**particles** — `mode`: `confetti` (burst up from x,y), `burst` (radial), `rain`, `snow`, `bubbles`,
`sparkles`; `count`, `colors`, `emoji` (use an emoji instead of shapes, e.g. "💸"), `size`, `speed`,
`spread`, `gravity`, `life`, `area [x, y, w, h]`, `seed`.

**progress** — video progress bar: `color`, `bg`, `height` 12, `pos` top|bottom, `radius`.

**model** — a real 3D object (GPU-rendered, lit, anti-aliased) that otherwise behaves like any layer (x/y,
in/out, loops, opacity, `shadow` = soft drop shadow). What to show (one of):
- `model`: built-in `cube box sphere torus donut ring cylinder cone pyramid diamond gem capsule coin plane`
  (`box` takes `dims: [w, h, d]`; `cube`/`box` take `bevel` 0..0.5; `torus` takes `tube`)
- `src`: a 3D file or URL — `.glb/.gltf` (best: materials + textures), `.obj` (+.mtl), `.stl`; anything Blender
  opens (`.fbx .ply .dae .usd/.usdz .blend .abc .x3d`) is converted once automatically. `up: "z"` for Z-up
  files (most STL/CAD). Models are centered and scaled so the largest side = `size`.
- `image` (or `video`): with `model` = texture (cube faces, sphere = equirect map, coin faces...); alone = a
  thick 3D card of the picture, cut to its alpha shape (cutout PNGs become 3D stickers). `w`/`h`, `cutout`, `crop`.
- `emoji`: "🔥" extruded into a chunky 3D emoji.

Keys: `size` 500 (px), `color` (overrides a file's materials), `tint` (multiplies), `metal` 0..1, `rough`
0..1, `shading` smooth|flat|toon|unlit, `wireframe` true|color, `glow` (emissive color), `rx`/`ry`/`rz`
(degrees, animatable; primitives default to a 3/4 view), `spin` (deg/s around the vertical axis, or
`[x, y, z]`), `fov` 30 (lower = flatter, animatable for dolly zoom), `light` studio|soft|dramatic|top|flat or
a direction `[x, y, z]`, `light_power`, `ambient`, `rim`, `outline` + `outline_color` (toon silhouette),
cards: `depth` (px), `bevel` (px, rounded edges), `side_color` (default: darker face / picture colors).
Lip-sync: `talk: true|"speaker"` squash-bounces the model with that voice; add `talk_src: "mouth-open.glb"` to
swap to a second model while the speaker talks instead (export both from the same scene so they line up — they
share the `src` model's centering/scale; give both identical bounds, e.g. two tiny anchor triangles at the corners).

**text3d** — extruded 3D text: all **text** styling keys (`text font size color gradient stroke box upper width
...`) + `depth` (default 0.28 × size), `bevel`, `side_color`, `metal`, `rough`, `shading`, `light`, `rx ry rz
spin fov outline`. E.g. `{"type": "text3d", "text": "WOW", "font": "Anton", "size": 220, "color": "#FFE600",
"side_color": "#b45309", "in": "tumble", "loop": "rock", "shadow": true}`.

### Captions

Auto-built from every spoken word (TTS lines and `transcribe`d footage), grouped into short chunks that
break at punctuation and scene changes. Styles:

| style | look |
|---|---|
| `bold` (default) | Poppins Black caps, white + black outline, active word yellow |
| `box` | active word on a colored rounded box |
| `karaoke` | spoken words fill with color as they're said, 5-word lines |
| `minimal` | sentence-case, soft shadow, no highlight |
| `single` | one big word at a time (Anton) |
| `pop` | Luckiest Guy, 2 words, active word bounces |

Override any of `font size color highlight stroke stroke_color words chars upper width word_space x y`.
Recommended `y` 45–72% (inside the safe zone, not covering the main visual).
Per speaker: `speakers: true` (each speaker gets its own highlight color; or a list of colors), `tags: true` (a
name pill above each caption + `[NAME]` labels in the `.srt`), and `cast.<name>.caption` (below). A caption chunk never
mixes two speakers.

## Multiple voices

Any number of voices per video: define each speaker once in `cast` and tag lines with `speaker`.

```json
{
  "cast": {
    "narrator": {"voice": "bm_george", "speed": 0.98, "caption": "#FFE14D"},
    "cell":     {"voice": "am_puck", "fx": "pitch:1.22", "caption": {"highlight": "#FF5C8A", "label": "BRAINCELL"}}
  },
  "captions": {"style": "bold", "tags": true},
  "scenes": [
    {"say": [{"speaker": "narrator", "text": "Okay. What did they do?"}, {"speaker": "cell", "text": "They existed."}]},
    {"say": "narrator: He's googling how to spell superior.\ncell: THE COMPUTER IS IN ON IT!"}
  ]
}
```

- Script shorthand: in a `say` string, a line starting with a `cast` name and a colon becomes that speaker's line
  (case-insensitive; lines without a prefix continue the previous speaker). Only cast names split, so ordinary
  colons ("Population: one.") stay text. Use the object form for per-line `delay`, `gap`, `speed`, `fx`.
- `cast.<name>.caption`: a color (= highlight) or `{highlight, color, stroke, stroke_color, font, size, upper,
  word_space, x, y, width, label, tag_color}`; `label` is the name tag text (default: the speaker name, uppercased).
- Lip-sync follows the speaker: a `character` with the same `name`, an `image` with `talk: "name"`, or a 3D
  `model` with `talk: "name"` (+ `talk_src`) only move on that speaker's lines.
- A scene's `voice` / a line's `voice` override the cast voice for one-offs (e.g. a narrator line in another voice).

### Transitions

`none`/`cut`, `fade`, `slide-left|right|up|down` (new scene slides over), `push-left`, `push-up`
(both move), `wipe`, `circle` (iris), `zoom`, `whip` (fast blurred push), `flash` (white flash), 3D `cube`
(scenes are faces of a turning cube, new one from the right), `cube-up` (from below), `flip` / `flip-up`
(card flip).
`{"type": "whip", "dur": 0.3, "ease": "inOutCubic", "sfx": "swoosh"|false}`; whoosh SFX is added
automatically for moving transitions. The previous scene is shown frozen on its last frame.

## Voices (Kokoro-82M, local, ~8x realtime)

Best English: `af_heart` (warm F), `af_bella` (energetic F), `af_nova` (narrator F), `am_michael`
(natural M), `am_fenrir` (punchy M), `am_onyx` (deep M), `am_puck` (playful M), `bm_george` (UK
documentary M), `bf_emma` (UK F), `bm_fable` (UK storyteller). `reel voices` lists all 54 (es, fr, hi,
it, ja, pt-br, zh too). Blend: `"af_heart:60,am_adam:40"`. `speed` 0.5–2.

Voice `fx` (chain with `+` or a list): `deep giant demon chipmunk kid old robot alien radio phone
megaphone echo reverb cave whisper`, `pitch:1.3`, raw `af:<ffmpeg audio filter>`.

## Music (procedural, GeneralUser GS soundfont)

`lofi upbeat epic suspense funny chill hype happy sad retro rock` (`reel music --list`). Seeded and
deterministic; ends on a final chord exactly at the video end (tempo nudged to fit). Change `seed` for a
different tune, `key` ("D", "F#"), `bpm`. Normalized to -16 LUFS, so `volume` behaves the same per
style. Or use your own file: `"music": "song.mp3"` / `{"src": ..., "start": 12}`.

## SFX (synthesized)

`pop click tick whoosh swoosh swipe ding correct wrong buzzer boom thud riser laser boing sparkle
glitch notify typing camera drumroll heartbeat` — options `pitch`, `dur` (riser, typing, drumroll),
`volume`.

## Fonts

Bundled: Poppins (SemiBold/Bold/ExtraBold/Black), Montserrat (variable 100–900), Anton, Bebas Neue,
Luckiest Guy, Bangers, Permanent Marker, Caveat (variable), Press Start 2P. Any system font works by
family name ("Noto Sans Bold", "DejaVu Serif"). Spec: `"Family Weight"` (`"Montserrat 800"`,
`"Poppins Black"`) or a .ttf path.

## Watermark

A channel watermark = global layers (they span the whole video). Top-left, 60% opacity, under the Shorts
top bar. Use your own logo file; `reel:` paths point into Reel's bundled `assets/` (here the Reel icon):

```json
{"type": "image", "src": "reel:brand/reel-icon.svg", "w": 66, "x": 46, "y": 150, "anchor": "left",
 "opacity": 0.6, "shadow": {"dx": 0, "dy": 2, "blur": 6, "color": "#00000099"}},
{"type": "text", "text": "@yourchannel", "font": "Poppins Bold", "size": 46, "x": 122, "y": 152, "anchor": "left",
 "opacity": 0.6, "shadow": {"dx": 0, "dy": 2, "blur": 6, "color": "#00000099"}}
```

Keep scene titles at y >= 13.5% so they clear it. (`reel-icon-dark.svg` is the variant for light backgrounds.)

## Importing images and 3D models

Any layer `src`/`image`/bg `image` can point straight at a file or URL — no import step needed. `reel import`
is for collecting assets into a project folder and seeing what you got:

```bash
reel import photo.HEIC meme.gif "https://.../cat.png" -d assets          # converts, auto-rotates, downscales >2160px
reel import portrait.jpg --cutout --outline 14 -d assets                    # background removed + white sticker border
reel import ~/Downloads/model.fbx -d assets --preview                       # -> assets/model.glb + 4-side preview PNG
reel import ~/Pictures/trip/ -d assets                                      # a whole folder (or a glob)
```

It prints a ready-to-paste layer per file and with `--preview` writes `import-preview.png` (look at it to check
cutouts and model orientation; use `up`, `rx`/`ry` to fix). `--cutout` uses a local ISNet model (downloads ~175 MB
once into `models/cutout`, ~1 s per image). Quick slideshow without a project:
`reel slideshow ~/Pictures/trip/*.jpg -o trip.mp4 --music chill`.

## 3D tips

- 3D renders on the GPU through headless OpenGL (EGL). The best device is picked automatically (discrete GPU >
  integrated > Mesa llvmpipe software) and cached in `~/.cache/reel/gl-device.json`; override with `REEL_GL_DEVICE=N`. Cost is ~1-3 ms per 3D layer per frame; `shadow` on 3D layers is cheap.
- A 3D layer is still a layer: place it with `x`/`y`, animate it with `in`/`out`/`loop`/keyframes, `rx`/`ry`
  keyframes for exact turns (`"ry": [[0, -30], ["@word", 30, "outBack"]]`), `spin` for constant rotation.
- Unknown orientation of an imported model: `reel import model.glb --preview` (shows ry 0/90/180/270).
- Big title in 3D: `text3d` with `in: "tumble"` or `"flip-x"` + `loop: "rock"` + `shadow: true`.
- Talking 3D character: model it twice (mouth closed / open) and use `src` + `talk_src` + `talk: "speaker"`;
  mood changes = more variants on separate layers cut by time (`end`/`start`).
- Template with everything: `reel new x.json -t 3d`.

## Editing real footage

- Quick: `reel jumpcut talk.mp4 -o tight.mp4` → `reel vertical tight.mp4 -o short.mp4 --captions --music chill`.
- Full control: one scene per kept range, `{"video": {"src": "raw.mp4", "trim": [12.5, 18], "fit": "blur", "transcribe": true}}`,
  then add text/emoji layers, `camera.punch` on key words, `sfx`, `music`. Template: `reel new x.json -t edit`.
- `reel transcribe raw.mp4` first to find timestamps of what's said.
- Paths in a project are relative to the project file (`~` works; `reel:...` = Reel's bundled assets).

## Gotchas

- Word cues match the **script** words (what you wrote in `say`), not whisper's spelling.
- A scene with no `say`, `video` or `dur` lasts 3 s.
- Layers default to the full scene; give `end`/`dur` or an `out` to remove them earlier.
- `x`/`y` place the layer's anchor (center by default). Line/arrow/path `points` are offsets from x,y.
- Long text: set `width` to wrap. Captions wrap at `width` 920.
- Unknown keys are warned about (typos) but ignored; unknown types/presets/cues are errors with the valid options.
- The cache can be wiped with `reel clean-cache` (voices/music regenerate on demand).
- `rx`/`ry` are camera-style: `rx: 20` looks down on the top of a cube, `ry: 30` shows its right face.
- The `loop` key is the motion preset list; an animated GIF loops by itself (`play: "once"` to stop on the last frame).
