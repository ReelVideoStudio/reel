# Third-party assets and models

Reel's own code is MIT (see `LICENSE`). These files are bundled or downloaded and keep their own licenses.

## Bundled in `assets/`

| asset | license | license text |
|---|---|---|
| Anton | SIL Open Font License 1.1 | `assets/fonts/licenses/Anton-OFL.txt` |
| Bangers | SIL Open Font License 1.1 | `assets/fonts/licenses/Bangers-OFL.txt` |
| Bebas Neue | SIL Open Font License 1.1 | `assets/fonts/licenses/BebasNeue-OFL.txt` |
| Caveat | SIL Open Font License 1.1 | `assets/fonts/licenses/Caveat-OFL.txt` |
| Montserrat | SIL Open Font License 1.1 | `assets/fonts/licenses/Montserrat-OFL.txt` |
| Poppins | SIL Open Font License 1.1 | `assets/fonts/licenses/Poppins-OFL.txt` |
| Press Start 2P | SIL Open Font License 1.1 | `assets/fonts/licenses/PressStart2P-OFL.txt` |
| Luckiest Guy | Apache License 2.0 | `assets/fonts/licenses/LuckiestGuy-LICENSE.txt` |
| Permanent Marker | Apache License 2.0 | `assets/fonts/licenses/PermanentMarker-LICENSE.txt` |
| GeneralUser GS 2.0.3 SoundFont (S. Christian Collins) | GeneralUser GS License v2.0: free for any use, including in software projects | `assets/soundfonts/LICENSE-GeneralUser-GS.txt` |

Fonts come from [Google Fonts](https://github.com/google/fonts). The font files are unmodified.

## Downloaded on first use (into `models/`, not part of the repo)

| model | used for | license |
|---|---|---|
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) ONNX via [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) | text to speech | Apache 2.0 |
| [faster-whisper base.en](https://huggingface.co/Systran/faster-whisper-base.en) (OpenAI Whisper) | word timings, transcription | MIT |
| [ISNet general-use](https://github.com/xuebinqin/DIS) via [rembg](https://github.com/danielgatis/rembg) releases | background removal (`cutout`) | Apache 2.0 |

## Python dependencies

skia-python (BSD-3), numpy (BSD-3), kokoro-onnx (MIT), faster-whisper (MIT), uharfbuzz (Apache 2.0),
PyYAML (MIT), moderngl (MIT). External tools used at runtime: FFmpeg, FluidSynth, fontconfig, and
optionally Blender (3D format conversion) and ImageMagick (HEIC/AVIF/PSD/JXL).
