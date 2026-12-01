"""Turn an audio-only recording into an audio-reactive video with animated subtitles.

  podcast-viz render episode.mp4 out.mp4 --visual A --subs K --words words.json
  podcast-viz render episode.mp4 out.mp4 --mix --transcribe --model ggml-large-v3-turbo.bin --language ru

Visual styles:   A neon orb, B pixel avatar, C generative ridges
Subtitle styles: K karaoke, T terminal typewriter, P single-word pop
Several letters = one style per segment, cycling (e.g. --visual ABC --subs KTP --segment 30).

Frames are drawn with PIL from FFT data and piped to ffmpeg. Needs numpy, Pillow, ffmpeg; whisper.cpp only for --transcribe.
"""
import argparse
import bisect
import json
import math
import os
import random
import subprocess
import sys

from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

def letters(allowed):
    def check(s):
        if not s or set(s.upper()) - set(allowed):
            raise argparse.ArgumentTypeError(f"use letters from {allowed}")
        return s.upper()
    return check


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("src", help="audio or video file (anything ffmpeg reads)")
ap.add_argument("out", help="output .mp4")
ap.add_argument("--visual", type=letters("ABC"), default="A", help="visual style per segment: A orb, B avatar, C ridges (default A)")
ap.add_argument("--subs", type=letters("KTP"), default="K", help="subtitle style per segment: K karaoke, T terminal, P pop (default K)")
ap.add_argument("--mix", action="store_true", help="ignore --visual/--subs and shuffle all 9 combinations")
ap.add_argument("--segment", type=float, default=60, help="seconds per segment (default 60)")
ap.add_argument("--start", type=float, default=0, help="start offset in seconds")
ap.add_argument("--duration", type=float, help="seconds to render (default: to the end)")
ap.add_argument("--words", help='words JSON [{"w","s","e"}] from `podcast-viz transcribe`, or "demo" for placeholder text')
ap.add_argument("--transcribe", action="store_true", help="run whisper.cpp on the fly (needs --model)")
ap.add_argument("--model", help="whisper.cpp ggml model file")
ap.add_argument("--vad-model", help="optional Silero VAD ggml model")
ap.add_argument("--language", default="auto", help="spoken language for whisper, e.g. en, ru (default auto)")
ap.add_argument("--title", help="title in the top-left corner (default: source file name)")
ap.add_argument("--tagline", default="", help="small line under the title")
ap.add_argument("--labels", action="store_true", help="show the current style names in the corner")
ap.add_argument("--height", type=int, default=1080, help="output height, 16:9 (default 1080)")
ap.add_argument("--crf", type=int, default=23, help="x264 quality, lower = better and bigger (default 23)")
ap.add_argument("--font", help="TTF/TTC for titles and subtitles (default: a system font)")
ARGS = ap.parse_args()
if ARGS.transcribe and not ARGS.model:
    ap.error("--transcribe needs --model")

SRC, OUT, START, SEG, DUR = ARGS.src, ARGS.out, ARGS.start, ARGS.segment, ARGS.duration
STYLES, SUBS = ARGS.visual, ARGS.subs
CUT = ["-ss", str(START)] + (["-t", str(DUR)] if DUR else [])
# ponytail: layout is fixed at 1920x1080 and scaled on output; draw at 2x and downscale if edges look jagged (4x slower)
W, H, FPS, SR, NFFT, NB = 1920, 1080, 30, 22050, 2048, 48
CX, CY = W // 2, H // 2
NAMES = {"A": "NEON ORB", "B": "PIXEL AVATAR", "C": "GENERATIVE RIDGES"}
FONTS = {False: ["/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"],
         True: ["/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "C:/Windows/Fonts/consola.ttf"]}


@lru_cache(None)
def font(size, mono=False, bold=False):
    for path in ([ARGS.font] if ARGS.font else []) + FONTS[mono]:
        for index in ([1, 0] if bold else [0]):  # index 1 is the Bold face in the macOS collections
            try:
                return ImageFont.truetype(path, size, index=index)
            except OSError:
                pass
    return ImageFont.load_default(size)


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


# ---------- audio analysis ----------
raw = subprocess.run(
    ["ffmpeg", "-v", "error", *CUT, "-i", SRC, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
    capture_output=True, check=True).stdout
audio = np.frombuffer(raw, dtype=np.float32)
NF = int(len(audio) / SR * FPS)
if NF <= FPS:
    sys.exit("no audio decoded — check the source file and --start")
if ARGS.mix:
    from batch import mix
    plan = mix(math.ceil(NF / FPS / SEG), random.Random(SRC))
    STYLES, SUBS = "".join(p[0] for p in plan), "".join(p[1] for p in plan)
audio = np.concatenate([audio, np.zeros(NFFT, np.float32)])
PEAK = float(np.percentile(np.abs(audio), 99.5)) or 1.0

edges = np.geomspace(80, 6000, NB + 1) * NFFT / SR  # voice range, log-spaced bands
win = np.hanning(NFFT)
mags = np.zeros((NF, NB))
rms = np.zeros(NF)
for i in range(NF):
    x = audio[i * SR // FPS:][:NFFT]
    sp = np.abs(np.fft.rfft(x * win))
    for b in range(NB):
        lo = int(edges[b])
        mags[i, b] = sp[lo:max(lo + 1, int(edges[b + 1]))].mean()
    rms[i] = math.sqrt(float((x * x).mean()))
mags = np.clip(mags / (np.percentile(mags, 97, axis=0) + 1e-9), 0, 1) ** 0.7  # per-band normalisation
rms = np.clip(rms / (np.percentile(rms, 95) + 1e-9), 0, 1)
S, ENV = np.zeros_like(mags), np.zeros(NF)  # fast attack, slow decay
for i in range(NF):
    S[i] = np.maximum(mags[i], S[i - 1] * 0.80) if i else mags[i]
    ENV[i] = max(rms[i], ENV[i - 1] * 0.85) if i else rms[i]
CUM = np.cumsum(ENV) / FPS  # "voice time": things driven by it move only while someone talks

random.seed(7)
PARTS = [(random.random() * W, random.random() * H, random.uniform(0.3, 1.2), random.uniform(0, 6.28), random.choice([2, 2, 3, 5]))
         for _ in range(90)]


def glow(fg, r=10):
    small = fg.resize((W // 4, H // 4)).filter(ImageFilter.GaussianBlur(r)).resize((W, H))
    return ImageChops.add(fg, small)


# ---------- A: neon orb ----------
yy, xx = np.mgrid[0:H, 0:W]
vig = 1 - np.clip(np.hypot((xx - CX) / W, (yy - CY) / H) * 1.3, 0, 1) ** 2
BG_A = Image.fromarray((np.stack([10 + 22 * yy / H, 8 + 4 * yy / H, 30 + 34 * yy / H], -1) * vig[..., None]).astype(np.uint8))


def particles(d, i, t, color):
    for x0, y0, spd, ph, sz in PARTS:
        x = (x0 + 40 * math.sin(t * 0.3 + ph)) % W
        y = (y0 - (18 * t + 240 * CUM[i]) * spd) % H
        d.ellipse([x, y, x + sz, y + sz], fill=lerp((0, 0, 0), color, 0.25 + 0.6 * ENV[i] * spd / 1.2))


def style_a(i, t):
    env = ENV[i]
    fg = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(fg)
    particles(d, i, t, (170, 200, 255))
    r0, n = 215 + 28 * env, NB * 2
    for j in range(n):
        v = S[i, j if j < NB else n - 1 - j]
        a = -math.pi / 2 + 2 * math.pi * j / n + t * 0.08
        c, s = math.cos(a), math.sin(a)
        col = lerp((0, 229, 255), (255, 60, 200), 0.5 + 0.5 * math.sin(a * 2 + t * 0.5))
        d.line([CX + c * r0, CY + s * r0, CX + c * (r0 + 14 + v * 270), CY + s * (r0 + 14 + v * 270)], fill=col, width=9)
    rr = r0 + 330 + 30 * env
    d.ellipse([CX - rr, CY - rr, CX + rr, CY + rr], outline=(40, 30, 90), width=2)
    ri = r0 - 16
    d.ellipse([CX - ri, CY - ri, CX + ri, CY + ri], fill=(14, 10, 36), outline=(230, 230, 255), width=4)
    # oscilloscope of the live voice inside the orb
    seg = audio[i * SR // FPS:][:720:3] / PEAK
    u = np.linspace(-0.85, 0.85, len(seg))
    pts = list(zip(CX + u * ri, CY - np.clip(seg, -1, 1) * ri * 0.6 * np.sqrt(1 - u * u)))
    d.line(pts, fill=(255, 255, 255), width=4, joint="curve")
    return ImageChops.add(BG_A, glow(fg))


# ---------- B: pixel avatar ----------
FACE = ["................", ".......AA.......", ".......OO.......", "...OOOOOOOOOO...", "..OHHHHHHHHHHO..", "..OHSSSSSSSSHO..",
        "..OSSSSSSSSSSO..", ".AOSEESSSSEESOA.", ".AOSEESSSSEESOA.", "..OSSSSSSSSSSO..", "..OSSSSNNSSSSO..", "..OSSSSSSSSSSO..",
        "..OSSSSSSSSSSO..", "..OSSSSSSSSSSO..", "..OOSSSSSSSSOO..", "....OOOOOOOO...."]
assert all(len(r) == 16 for r in FACE) and len(FACE) == 16
PAL = {"O": (16, 14, 28), "H": (120, 90, 255), "S": (60, 255, 170), "E": (255, 255, 255), "N": (30, 200, 130), "A": (255, 210, 60)}
TWINKLE = [(random.randrange(W // 12) * 12, random.randrange(H // 12) * 12, random.uniform(1, 4), random.uniform(0, 6.28)) for _ in range(70)]
peaks = [0.0] * 20


def style_b(i, t):
    env = ENV[i]
    im = Image.new("RGB", (W, H), (12, 12, 20))
    d = ImageDraw.Draw(im)
    for x, y, sp, ph in TWINKLE:
        if math.sin(t * sp + ph) > 0.5:
            d.rectangle([x, y, x + 11, y + 11], fill=(40, 36, 80))
    P, fx, fy0 = 30, 170, 225  # card ends at y=815 so subtitles below never touch it
    d.rounded_rectangle([fx - 40, fy0 - 40, fx + 520, fy0 + 590], 24, fill=(26, 22, 48), outline=(60, 255, 170), width=6)
    fy = fy0 - int(env * 3) * 8  # head bobs in pixel steps with the voice
    g = [list(r) for r in FACE]
    if int(t * FPS) % 96 < 4:  # blink
        g[7][4:6] = g[7][10:12] = "SS"
        g[8][4:6] = g[8][10:12] = "OO"
    else:
        px = 1 if math.sin(t * 0.7) > 0 else 0
        g[8][4 + px] = g[8][10 + px] = "O"
    mouth = min(3, int(env * 4))  # mouth opens with loudness
    lo, hi = (6, 10) if mouth == 0 else (5, 11) if mouth < 3 else (4, 12)
    for c in range(lo, hi):
        g[12][c] = "O"
        if mouth >= 2:
            g[13][c] = "T"
    for r in range(16):
        for c in range(16):
            ch = g[r][c]
            if ch != ".":
                d.rectangle([fx + c * P, fy + r * P, fx + c * P + P - 1, fy + r * P + P - 1], fill=PAL.get(ch, (255, 80, 140)))
    f = font(30, True)
    d.text((fx, fy0 + 510), "SPEAKER #0001", font=f, fill=(200, 200, 230))
    if env > 0.12 and int(t * 2) % 2 == 0:
        d.ellipse([fx + 330, fy0 + 517, fx + 352, fy0 + 539], fill=(255, 60, 90))
    d.text((fx + 364, fy0 + 510), "ON AIR", font=f, fill=(255, 60, 90) if env > 0.12 else (90, 80, 120))
    # block equaliser with falling peak caps
    ex, eb, rows = 900, 740, 14
    cols = S[i, :40].reshape(20, 2).mean(1)
    for c in range(20):
        lit = int(cols[c] * rows + 0.5)
        peaks[c] = max(lit, peaks[c] - 0.25)
        for r in range(rows):
            x, y = ex + c * 46, eb - r * 38
            col = (28, 26, 46)
            if r < lit:
                col = lerp((60, 255, 170), (255, 210, 60), r / 7) if r < 7 else lerp((255, 210, 60), (255, 60, 200), (r - 7) / 7)
            elif r == int(peaks[c]) and peaks[c] > 0.5:
                col = (255, 255, 255)
            d.rectangle([x, y, x + 37, y + 29], fill=col)
    d.text((ex, eb + 50), "VOICE // 80 Hz - 6 kHz", font=font(28, True), fill=(90, 80, 120))
    return im


# ---------- C: generative ridges ----------
def style_c(i, t):
    env, bg = ENV[i], (8, 6, 18)
    fg = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(fg)
    particles(d, i, t, (255, 200, 220))
    r = 190 + 55 * env
    d.ellipse([CX - r, 400 - r, CX + r, 400 + r], fill=lerp((200, 50, 110), (255, 120, 90), env))
    u = np.linspace(0, 1, 192)
    taper = np.sin(np.pi * u) ** 0.7
    for k in range(35, -1, -1):  # back to front, each ridge occludes the ones behind
        s = 1 / (1 + 0.09 * k)
        b = S[max(0, i - 2 * k)]  # older sound further back -> the voice ripples into the distance
        prof = np.interp(u, np.linspace(0, 1, NB * 2), np.concatenate([b[::-1], b]))
        prof = np.convolve(prof, [0.1, 0.2, 0.4, 0.2, 0.1], "same") * taper
        yb, hw = 430 + 570 * s, 950 * (0.35 + 0.65 * s)
        pts = list(zip(CX + (u * 2 - 1) * hw, yb - prof * 270 * s))
        d.polygon(pts + [(CX + hw, yb + 60), (CX - hw, yb + 60)], fill=bg)
        d.line(pts, fill=lerp((60, 80, 255), (255, 70, 180), s ** 1.5), width=max(2, int(5 * s)), joint="curve")
    return glow(fg, 6)


# ---------- subtitles ----------
def demo_words():  # placeholder text timed to voice energy; stands in until a real transcript is passed
    txt = "this is placeholder subtitle text real words appear after speech recognition".split()
    out, i = [], 0
    while i < NF:
        j = i
        while j < NF and ENV[j] > 0.15 and j - i < 12:
            j += 1
        if j - i >= 4:
            out.append((txt[len(out) % len(txt)], i / FPS, j / FPS))
        i = j + 1
    return out


def snap(words):
    """Whisper stretches the first word after a pause back over the whole silence (one word can 'last' a minute),
    so its subtitle showed up while nobody was talking. Pull every word onto the voice and cap its length."""
    out = []
    for w, s, e in words:
        i0, i1 = max(0, int(s * FPS)), min(NF, int(e * FPS) + 1)
        v = np.flatnonzero(rms[i0:i1] > 0.12)
        if len(v):
            s, e = max(s, (i0 + v[0]) / FPS), min(e, (i0 + v[-1] + 1) / FPS)
        out.append((w, max(s, e - 0.35 - 0.09 * len(w)), e))  # still too long: the word itself sits at the end
    return out


if ARGS.words == "demo":
    WORDS = demo_words()
elif ARGS.words or ARGS.transcribe:
    if ARGS.words:
        with open(ARGS.words, encoding="utf-8") as fh:
            found = json.load(fh)
    else:
        from transcribe import transcribe
        found = transcribe(SRC, ARGS.model, ARGS.language, ARGS.vad_model, START, NF / FPS)
    WORDS = snap([(w["w"], w["s"] - START, w["e"] - START) for w in found if START <= w["s"] < START + NF / FPS])
else:
    WORDS = []
PHRASES, cur = [], []
for w in WORDS:  # a phrase = up to 4 words / 24 chars, broken at pauses
    if cur and (len(cur) >= 4 or w[1] - cur[-1][2] > 0.6 or sum(len(x[0]) for x in cur) + len(w[0]) > 24):
        PHRASES.append(cur)
        cur = []
    cur.append(w)
if cur:
    PHRASES.append(cur)
PH_STARTS = [p[0][1] for p in PHRASES]
ACCENT = {"A": (0, 229, 255), "B": (60, 255, 170), "C": (255, 70, 180)}
SUBNAMES = {"K": "KARAOKE", "T": "TERMINAL", "P": "POP"}
INK, POP_COLS = (8, 6, 18), [(255, 255, 255), (255, 210, 60), (0, 229, 255)]


def draw_subs(d, t, kind, acc):
    k = bisect.bisect_right(PH_STARTS, t) - 1
    if k < 0 or t > PHRASES[k][-1][2] + 0.6:
        return
    ph = PHRASES[k]
    ci = max(j for j, w in enumerate(ph) if w[1] <= t)
    word, ws, we = ph[ci]
    tau = t - ws
    if kind == "K":  # whole phrase, spoken words light up, current word sits on a popping pill
        f = font(66, bold=True)
        sp, widths = f.getlength(" "), [f.getlength(x[0]) for x in ph]
        x = CX - (sum(widths) + sp * (len(ph) - 1)) / 2
        y = H - 200 + 30 * max(0, 1 - (t - ph[0][1]) / 0.15)  # phrase slides up into place
        for j, (txt, _, e) in enumerate(ph):
            if j == ci and t <= e + 0.15:
                pad = 14 * (1 + 0.6 * max(0, 1 - tau / 0.15))
                d.rounded_rectangle([x - pad, y - pad + 4, x + widths[j] + pad, y + 70 + pad], 18, fill=acc)
                d.text((x, y), txt, font=f, fill=INK)
            else:
                d.text((x, y), txt, font=f, fill=(255, 255, 255) if j <= ci else (120, 115, 150), stroke_width=5, stroke_fill=INK)
            x += widths[j] + sp
    elif kind == "P":  # one big word at a time, springs in with overshoot
        s = 1 - 0.5 * math.exp(-14 * tau) * math.cos(22 * tau)
        d.text((CX, H - 190), word.upper(), font=font(int(130 * s), bold=True), fill=POP_COLS[(k + ci) % 3],
               anchor="mm", stroke_width=10, stroke_fill=INK)
    else:  # T: terminal line, letters are typed as the word is spoken
        f = font(46, mono=True)
        done = " ".join(x[0] for x in ph[:ci])
        typed = word[:max(1, math.ceil(len(word) * min(1, tau / max(0.05, we - ws))))]
        txt = "> " + (done + " " if done else "") + typed
        x0, y0 = CX - 620, H - 122
        d.rounded_rectangle([x0, y0, CX + 620, y0 + 90], 14, fill=(12, 12, 20), outline=acc, width=4)
        d.text((x0 + 30, y0 + 18), txt, font=f, fill=(230, 255, 240))
        if int(t * 3) % 2 == 0:
            cx = x0 + 36 + f.getlength(txt)
            d.rectangle([cx, y0 + 20, cx + 26, y0 + 68], fill=acc)


# ---------- render ----------
enc = subprocess.Popen(
    ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
     *CUT, "-i", SRC, "-map", "0:v", "-map", "1:a", "-vf", f"scale=-2:{ARGS.height}:flags=lanczos",
     "-c:v", "libx264", "-preset", "veryfast", "-crf", str(ARGS.crf), "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-shortest", OUT],
    stdin=subprocess.PIPE)
DRAW = {"A": style_a, "B": style_b, "C": style_c}
F_SM = font(30)
title, tsize = ARGS.title if ARGS.title is not None else os.path.splitext(os.path.basename(SRC))[0], 64
while tsize > 40 and font(tsize).getlength(title) > W - 140:  # long titles shrink, then get cut
    tsize -= 4
F_BIG = font(tsize)
while F_BIG.getlength(title) > W - 140:
    title = title[:-2].rstrip() + "…"
for i in range(NF):
    t = i / FPS
    seg = int(t // SEG)
    st, sub = STYLES[seg % len(STYLES)], SUBS[seg % len(SUBS)]
    im = DRAW[st](i, t)
    d = ImageDraw.Draw(im)
    if PHRASES:
        draw_subs(d, t, sub, ACCENT[st])
    d.text((70, 50), title, font=F_BIG, fill=(255, 255, 255))
    d.text((72, 124), ARGS.tagline, font=F_SM, fill=(170, 160, 210))
    if ARGS.labels:
        d.text((W - 70, 60), NAMES[st] + (" + " + SUBNAMES[sub] if PHRASES else ""), font=F_SM, fill=(255, 210, 60), anchor="ra")
    sec = int(START + t)
    d.text((W - 70, H - 80), f"{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}", font=font(30, True), fill=(170, 160, 210), anchor="ra")
    enc.stdin.write(im.tobytes())
enc.stdin.close()
sys.exit(enc.wait())
