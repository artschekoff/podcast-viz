"""Word-level timestamps from a recording, using a local whisper.cpp (`whisper-cli`). No network.

  podcast-viz transcribe SRC words.json --model ggml-large-v3-turbo.bin [--language ru] [--vad-model ggml-silero.bin]

Output: [{"w": word, "s": start_sec, "e": end_sec}, ...] in source time.
"""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def transcribe(src, model, language="auto", vad_model=None, start=0.0, duration=None):
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "a.wav"  # whisper.cpp wants 16 kHz mono wav
        cut = ["-ss", str(start)] + (["-t", str(duration)] if duration else [])
        subprocess.run(["ffmpeg", "-v", "error", *cut, "-i", str(src), "-ac", "1", "-ar", "16000", str(wav)], check=True)
        vad = ["--vad", "-vm", str(vad_model)] if vad_model else []  # VAD = fewer made-up words on silence
        subprocess.run(["whisper-cli", "-m", str(model), "-l", language, "-ml", "1", "-sow", "-oj", "-of", str(Path(tmp) / "a"),
                        "-np", *vad, str(wav)], check=True, capture_output=True)
        segs = json.loads((Path(tmp) / "a.json").read_text(encoding="utf-8", errors="replace"))["transcription"]
    words = [{"w": w, "s": start + x["offsets"]["from"] / 1000, "e": start + x["offsets"]["to"] / 1000}
             for x in segs if (w := x["text"].strip().rstrip(".,…"))]
    return sorted(words, key=lambda w: w["s"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out", help="words JSON to write")
    ap.add_argument("--model", required=True, help="whisper.cpp ggml model file")
    ap.add_argument("--language", default="auto", help="spoken language code, e.g. en, ru (default: auto-detect)")
    ap.add_argument("--vad-model", help="optional Silero VAD ggml model")
    a = ap.parse_args()
    words = transcribe(a.src, a.model, a.language, a.vad_model)
    Path(a.out).write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    print(f"{len(words)} words -> {a.out}")


if __name__ == "__main__":
    main()
