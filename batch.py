"""Render every recording in a folder, each with its own shuffled mix of visual and subtitle styles.

  podcast-viz batch SRC_DIR OUT_DIR --model ggml-large-v3-turbo.bin [--language ru] [--workers 6] [--segment 60]

Writes OUT_DIR/<source name>.mp4 and transcripts OUT_DIR/words/<source name>.json. Without --model the videos
have no subtitles. Finished outputs and byte-identical duplicates are skipped, so it is safe to re-run.
Starts only ffprobe, ffmpeg, whisper-cli and itself. No network.
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from transcribe import transcribe

HERE = Path(__file__).parent
COMBOS = [v + s for v in "ABC" for s in "KTP"]  # visual x subtitle style
LOCK = threading.Lock()  # one transcription at a time: the GPU is the bottleneck


def mix(n, rng):
    """n segments: every round uses all 9 combos once, never the same visual twice in a row."""
    out = []
    while len(out) < n:
        rnd = COMBOS[:]
        rng.shuffle(rnd)
        seq = out[-1:] + rnd
        if all(a[0] != b[0] for a, b in zip(seq, seq[1:])):
            out += rnd
    return out[:n]


def title_of(path):
    """Readable title from a file name: text inside «…» if present, no emoji (fonts cannot draw them)."""
    m = re.search(r"«(.*)»|«(.*)", path.stem)
    t = (m.group(1) or m.group(2)) if m else path.stem
    t = re.sub(r"https___t\.co_\w+", "", t).replace("&amp_", "&").replace("_ ", ": ")
    t = "".join(c for c in t if c.isalnum() or c in " .,:;!?()#@&-«»/+")
    return re.sub(r"\s+", " ", t).strip(" .:")


def render(src, out, a):
    words = out.parent / "words" / (src.stem + ".json")
    if a.model and not words.exists():
        try:
            with LOCK:
                data = transcribe(src, a.model, a.language, a.vad_model)
            words.parent.mkdir(exist_ok=True)
            words.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        except Exception as e:  # a failed transcript must not stop the batch; the video is rendered without subtitles
            print(f"WARN {src.name}  transcription failed: {str(e)[-200:]}", flush=True)
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(src)],
                               capture_output=True, text=True, check=True).stdout)
    plan = mix(math.ceil(dur / a.segment), random.Random(src.name))
    part = out.with_suffix(".part.mp4")
    exe = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, str(HERE / "cli.py")]
    cmd = exe + ["render", str(src), str(part), "--segment", str(a.segment),
           "--visual", "".join(p[0] for p in plan), "--subs", "".join(p[1] for p in plan),
           "--title", title_of(src), "--tagline", a.tagline, "--height", str(a.height)]
    r = subprocess.run(cmd + (["--words", str(words)] if words.exists() else []), capture_output=True, text=True)
    if r.returncode == 0:
        os.replace(part, out)
    print(("OK   " if r.returncode == 0 else "FAIL ") + src.name + ("" if words.exists() else "  [no subtitles]")
          + ("\n     " + r.stderr.strip()[-300:] if r.returncode else ""), flush=True)


def main():
    plan = mix(40, random.Random(1))  # self-check
    assert len(plan) == 40 and set(plan) == set(COMBOS) and all(x[0] != y[0] for x, y in zip(plan, plan[1:]))
    assert title_of(Path("(1) Host_ «Talk_ Time &amp_ x 🔥 https___t.co_abc» _ Site.mp4")) == "Talk: Time & x"

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--model", help="whisper.cpp ggml model; omit to render without subtitles")
    ap.add_argument("--vad-model", help="optional Silero VAD ggml model")
    ap.add_argument("--language", default="auto")
    ap.add_argument("--workers", type=int, default=6, help="parallel renders (default 6)")
    ap.add_argument("--segment", type=float, default=60, help="seconds per style combo (default 60)")
    ap.add_argument("--tagline", default="")
    ap.add_argument("--height", type=int, default=1080)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    seen, jobs = {}, []
    for src in sorted(p for p in a.src_dir.iterdir() if p.suffix.lower() in (".mp4", ".m4a", ".mp3", ".wav", ".flac", ".ogg")):
        h = hashlib.md5(src.read_bytes()).hexdigest()
        out = a.out_dir / (src.stem + ".mp4")
        if h in seen:
            print(f"SKIP {src.name}  [same file as {seen[h]}]", flush=True)
        elif out.exists():
            print(f"DONE {src.name}", flush=True)
        else:
            jobs.append((src, out))
        seen.setdefault(h, src.name)
    jobs.sort(key=lambda j: -j[0].stat().st_size)  # longest first, so the tail of the batch is not one huge file
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda j: render(*j, a), jobs))


if __name__ == "__main__":
    main()
