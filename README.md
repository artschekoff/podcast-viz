![podcast-viz](docs/hero.jpg)

# podcast-viz

Turn an audio-only recording — a podcast, a Twitter/X Space, a voice call — into a video you can post:
audio-reactive visuals plus animated, word-timed subtitles. One command, everything runs on your machine.

![demo](docs/demo.gif)

With sound: [docs/sample.mp4](docs/sample.mp4) (18 seconds, three visual styles × three subtitle styles).

## The problem it solves

Video platforms want a picture, and a recording of people talking has none. The usual fix is a static cover
image, which nobody watches, or hours in a video editor per episode. `podcast-viz` renders the whole episode
unattended: the picture moves with the voice, and the words appear on screen as they are spoken.

- **No editor, no project files.** Frames are drawn in Python from the audio spectrum and piped to `ffmpeg`.
- **Local and private.** Speech recognition is done by [whisper.cpp](https://github.com/ggml-org/whisper.cpp) on your machine. Nothing is uploaded.
- **Mixable.** Three visual styles and three subtitle styles; use one, alternate them, or shuffle all nine pairs.
- **Batch mode.** Point it at a folder and get one video per recording.

## Styles

Real frames from the tool:

![the three visual styles with the three subtitle styles](docs/styles.png)

| `--visual` | Look |
|---|---|
| `A` | **Neon orb** — radial equalizer around a glowing orb with a live oscilloscope inside |
| `B` | **Pixel avatar** — pixel character whose mouth follows the voice, plus a block equalizer |
| `C` | **Generative ridges** — neon ridgelines receding to a pulsing sun; older sound is drawn further back |

| `--subs` | Look |
|---|---|
| `K` | **Karaoke** — the phrase is shown, the current word is highlighted |
| `T` | **Terminal** — words are typed into a console line as they are spoken |
| `P` | **Pop** — one big word at a time, springing in |

## Install

### 1. Get `podcast-viz`

Download the build for your system from the [latest release](https://github.com/artschekoff/podcast-viz/releases/latest):

| System | File | Then |
|---|---|---|
| macOS (Apple silicon) | `podcast-viz_<version>_arm64.dmg` | open it and run the `install` line from `INSTALL.txt` |
| Linux x86-64 | `podcast-viz_<version>_linux_x86_64.tar.gz` | unpack, put `podcast-viz` on your `PATH` |
| Windows x86-64 | `podcast-viz_<version>_windows_x86_64.zip` | unpack, put `podcast-viz.exe` on your `PATH` |

The builds are not signed. On macOS, if the system blocks the file, run
`xattr -d com.apple.quarantine /usr/local/bin/podcast-viz`.

Or run it from source with Python 3.9+ (use `python3 cli.py` wherever this page says `podcast-viz`):

```bash
git clone https://github.com/artschekoff/podcast-viz.git
cd podcast-viz
python3 -m pip install -r requirements.txt
python3 cli.py --version
```

### 2. Install the tools it calls

`podcast-viz` does not bundle them; they must be on your `PATH`.

| Tool | Needed for | macOS | Debian / Ubuntu | Windows |
|---|---|---|---|---|
| `ffmpeg`, `ffprobe` | always: decoding audio, encoding video | `brew install ffmpeg` | `sudo apt install ffmpeg fonts-dejavu` | `choco install ffmpeg` |
| `whisper-cli` ([whisper.cpp](https://github.com/ggml-org/whisper.cpp)) | subtitles only | `brew install whisper-cpp` | build from source | download from its releases |

### 3. Download a speech model (subtitles only)

Once, about 1.6 GB for the recommended model:

```bash
curl -L -o ggml-large-v3-turbo.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin
```

Optionally add a Silero VAD model (`--vad-model`), which stops whisper from inventing words during silence —
see the [VAD section of the whisper.cpp README](https://github.com/ggml-org/whisper.cpp#voice-activity-detection-vad).

### Check that it works

No recording at hand? Render six seconds of a synthetic tone:

```bash
ffmpeg -f lavfi -i "sine=frequency=220:duration=6,tremolo=f=3:d=0.9" tone.wav
podcast-viz render tone.wav tone.mp4 --mix --segment 2 --words demo
```

`tone.mp4` should show three styles, two seconds each, with placeholder subtitles.

## Usage

One style, subtitles recognised on the fly:

```bash
podcast-viz render episode.mp4 out.mp4 --visual A --subs K \
  --transcribe --model ggml-large-v3-turbo.bin --language en --title "Episode 1"
```

Alternate styles every 30 seconds (letters cycle per segment):

```bash
podcast-viz render episode.mp4 out.mp4 --visual ABC --subs KTP --segment 30 --words words.json
```

Shuffle all nine pairs, never the same visual twice in a row:

```bash
podcast-viz render episode.mp4 out.mp4 --mix --words words.json
```

A 20-second preview from minute 10, with style names in the corner:

```bash
podcast-viz render episode.mp4 preview.mp4 --start 600 --duration 20 --segment 5 --mix --labels --words demo
```

Transcribe once and reuse the result (handy when you re-render with other styles):

```bash
podcast-viz transcribe episode.mp4 words.json --model ggml-large-v3-turbo.bin --language en
```

A whole folder, six renders in parallel, each file with its own shuffle:

```bash
podcast-viz batch recordings/ videos/ --model ggml-large-v3-turbo.bin --language en
```

`batch` writes `videos/<name>.mp4` and `videos/words/<name>.json`, skips finished files and
byte-identical duplicates, and can be stopped and re-run.

### Options of `podcast-viz render`

| Option | Default | Meaning |
|---|---|---|
| `--visual` | `A` | visual style letters, one per segment, cycling |
| `--subs` | `K` | subtitle style letters, one per segment, cycling |
| `--mix` | off | shuffle all nine visual × subtitle pairs instead |
| `--segment` | `60` | seconds per segment |
| `--start`, `--duration` | whole file | render only a part |
| `--words` | none | words JSON from `podcast-viz transcribe`, or `demo` for placeholder text |
| `--transcribe`, `--model`, `--vad-model`, `--language` | off | run whisper.cpp on the fly |
| `--title`, `--tagline` | file name, empty | text in the top-left corner |
| `--labels` | off | show the current style names |
| `--height` | `1080` | output height (16:9) |
| `--crf` | `23` | x264 quality; lower is better and bigger |
| `--font` | system font | TTF/TTC for all text |

Without `--words` or `--transcribe` the video has no subtitles.

The words file is plain JSON, so you can also bring a transcript from any other tool:

```json
[{"w": "hello", "s": 12.34, "e": 12.71}, {"w": "world", "s": 12.71, "e": 13.05}]
```

## Good to know

- **Speed.** Rendering takes about as long as the recording itself per process on an Apple-silicon laptop
  (style `B` is roughly three times faster than `A` and `C`). `podcast-viz batch` runs several files at once.
- **Size.** Around 0.5 MB per second of 1080p video at the default quality.
- **Memory.** The whole audio track is analysed in memory: roughly 1 GB per three hours of recording.
- **Text.** Titles and subtitles use a system font, which has no emoji; `batch` strips them from titles.
- **Recognition.** Names and foreign words are written the way whisper heard them. Check before publishing.
- **Layout** is designed for 16:9; `--height` scales the finished frame.

## Building

The Python code is frozen into a single executable with [PyInstaller](https://pyinstaller.org). `make` creates
its own virtualenv in `.venv`, so nothing is installed system-wide.

| Command | What it does |
|---|---|
| `make validate` | compile check plus an end-to-end render of a synthetic tone (needs `ffmpeg`) |
| `make build` | `dist/podcast-viz` for the current platform |
| `make dmg` | macOS: `dist/podcast-viz_<version>_<arch>.dmg` |
| `make pack` | the artifact for the current platform (`.dmg` on macOS, `.tar.gz` on Linux) |
| `make install` | build and copy to `/usr/local/bin` |
| `make release` | validate, ask for a major/minor/patch bump, build the `.dmg`, tag, publish a GitHub release |
| `make clean` | remove build output |

PyInstaller cannot cross-compile, so the Linux and Windows executables are built by GitHub Actions
(`.github/workflows/release.yml`) when a release is published, smoke-tested there, and attached to the same release.
