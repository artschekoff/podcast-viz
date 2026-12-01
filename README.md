![podcast-viz](docs/banner.png)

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

You need Python 3.9+, `ffmpeg`, and two Python packages. `whisper.cpp` is only needed for subtitles.

```bash
# macOS
brew install ffmpeg whisper-cpp

# Debian / Ubuntu (build whisper.cpp from source for subtitles, see its README)
sudo apt install ffmpeg fonts-dejavu

git clone https://github.com/artschekoff/podcast-viz.git
cd podcast-viz
python3 -m pip install -r requirements.txt
```

For subtitles, download a whisper.cpp model once (about 1.6 GB for the recommended one):

```bash
curl -L -o ggml-large-v3-turbo.bin \
  https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin
```

Optionally add a Silero VAD model (`--vad-model`), which stops whisper from inventing words during silence —
see the [VAD section of the whisper.cpp README](https://github.com/ggml-org/whisper.cpp#voice-activity-detection-vad).

| Dependency | Needed for | Notes |
|---|---|---|
| Python ≥ 3.9 | everything | |
| `numpy`, `Pillow` ≥ 10.1 | drawing frames | `requirements.txt` |
| `ffmpeg`, `ffprobe` | decoding audio, encoding video | must be on `PATH` |
| `whisper-cli` (whisper.cpp) | subtitles | must be on `PATH`; plus a ggml model file |

### Check that it works

No recording at hand? Render six seconds of a synthetic tone:

```bash
ffmpeg -f lavfi -i "sine=frequency=220:duration=6,tremolo=f=3:d=0.9" tone.wav
python3 podcast_viz.py tone.wav tone.mp4 --mix --segment 2 --words demo
```

`tone.mp4` should show three styles, two seconds each, with placeholder subtitles.

## Usage

One style, subtitles recognised on the fly:

```bash
python3 podcast_viz.py episode.mp4 out.mp4 --visual A --subs K \
  --transcribe --model ggml-large-v3-turbo.bin --language en --title "Episode 1"
```

Alternate styles every 30 seconds (letters cycle per segment):

```bash
python3 podcast_viz.py episode.mp4 out.mp4 --visual ABC --subs KTP --segment 30 --words words.json
```

Shuffle all nine pairs, never the same visual twice in a row:

```bash
python3 podcast_viz.py episode.mp4 out.mp4 --mix --words words.json
```

A 20-second preview from minute 10, with style names in the corner:

```bash
python3 podcast_viz.py episode.mp4 preview.mp4 --start 600 --duration 20 --segment 5 --mix --labels --words demo
```

Transcribe once and reuse the result (handy when you re-render with other styles):

```bash
python3 transcribe.py episode.mp4 words.json --model ggml-large-v3-turbo.bin --language en
```

A whole folder, six renders in parallel, each file with its own shuffle:

```bash
python3 batch.py recordings/ videos/ --model ggml-large-v3-turbo.bin --language en
```

`batch.py` writes `videos/<name>.mp4` and `videos/words/<name>.json`, skips finished files and
byte-identical duplicates, and can be stopped and re-run.

### Options of `podcast_viz.py`

| Option | Default | Meaning |
|---|---|---|
| `--visual` | `A` | visual style letters, one per segment, cycling |
| `--subs` | `K` | subtitle style letters, one per segment, cycling |
| `--mix` | off | shuffle all nine visual × subtitle pairs instead |
| `--segment` | `60` | seconds per segment |
| `--start`, `--duration` | whole file | render only a part |
| `--words` | none | words JSON from `transcribe.py`, or `demo` for placeholder text |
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
  (style `B` is roughly three times faster than `A` and `C`). `batch.py` runs several files at once.
- **Size.** Around 0.5 MB per second of 1080p video at the default quality.
- **Memory.** The whole audio track is analysed in memory: roughly 1 GB per three hours of recording.
- **Text.** Titles and subtitles use a system font, which has no emoji; `batch.py` strips them from titles.
- **Recognition.** Names and foreign words are written the way whisper heard them. Check before publishing.
- **Layout** is designed for 16:9; `--height` scales the finished frame.
