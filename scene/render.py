"""Turn last_night_of_the_year.py into the profile animation.

The scene script draws 360x400 RGB frames. This file converts every frame to
coloured ASCII (180x100 cells, 4x8 px each), puts a title bar and a code panel
showing the script's own source under it, and writes the 720x1280 result.

    python scene/render.py                      # assets/last_night_of_the_year.mp4
    python scene/render.py --png out 0 72 300   # selected frames as PNG
    python scene/render.py --gif                # mp4 -> gif (gifski/gifsicle)
"""
import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import PIL.ImageDraw
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.path.join(HERE, "last_night_of_the_year.py")
FPS = 24
OW, OH = 720, 1280
SCENE_H = 800
BAR_Y0, BAR_Y1 = 800, 851

# ───────────────────────── fonts ─────────────────────────
FONT_PATHS = [
    os.path.join(HERE, "fonts", "JetBrainsMono-Regular.ttf"),
    "JetBrainsMono-Regular.ttf",
    "DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
]


def font(size):
    for p in FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    raise SystemExit("no monospace font found (JetBrains Mono or DejaVu Sans Mono)")


# ───────────────────────── the scene ─────────────────────────
def load_scene():
    spec = importlib.util.spec_from_file_location("last_night_of_the_year", SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ImageDraw = PIL.ImageDraw  # line 2 of the script only imports Image
    return mod.fireworks()


# ───────────────────────── ASCII ─────────────────────────
CW, CH = 4, 8            # one cell on screen
SW, SH = 2, 4            # one cell in scene pixels
COLS, ROWS = 180, 100
GLYPHS = " _=vY0T|Il[]()/\\"
RAMP = "_=vY0"
SS = 10                  # supersampling for the glyph tiles
GLYPH_SIZE = 6.67        # px; JetBrains Mono advance is 0.6 em -> 4 px
BASELINE = 6.2           # px from the top of the 8 px line
COVER_GAMMA = 0.85
BLANK = 0.105            # below this a cell stays empty
TONE_GAIN, TONE_GAMMA = 0.70, 0.30
SATURATION = 0.72
BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16


def glyph_tiles():
    f = font(GLYPH_SIZE * SS)
    tiles = []
    for ch in GLYPHS:
        im = Image.new("L", (CW * SS, CH * SS), 0)
        if ch != " ":
            ImageDraw.Draw(im).text((0, BASELINE * SS), ch, font=f, fill=255, anchor="ls")
        a = np.asarray(im).astype(np.float32).reshape(CH, SS, CW, SS).mean((1, 3)) / 255
        tiles.append(np.clip(a / max(a.max(), 1e-6), 0, 1) ** COVER_GAMMA)
    return np.stack(tiles)


TILES = None
BAYER_CELLS = np.tile(BAYER, (ROWS // 4, COLS // 4))
GI = {c: i for i, c in enumerate(GLYPHS)}


def to_ascii(scene):
    """scene: (400, 360, 3) uint8 -> (800, 720, 3) float32 in 0..1"""
    global TILES
    if TILES is None:
        TILES = glyph_tiles()
    s = scene.astype(np.float32) / 255
    cells = s.reshape(ROWS, SH, COLS, SW, 3).transpose(0, 2, 1, 3, 4).reshape(ROWS, COLS, SH * SW, 3)
    lum = cells @ np.array([0.299, 0.587, 0.114], np.float32)
    m = lum.mean(-1)
    k = lum.argmax(-1)
    peak = np.take_along_axis(cells, k[..., None, None], 2)[:, :, 0]
    col = 0.55 * cells.mean(2) + 0.45 * peak
    b = 0.55 * m + 0.45 * lum.max(-1)

    # neighbourhood structure on the cell grid
    p = np.pad(m, 1, mode="edge")
    gx = p[1:-1, 2:] - p[1:-1, :-2]
    gy = p[2:, 1:-1] - p[:-2, 1:-1]
    lx = m - 0.5 * (p[1:-1, 2:] + p[1:-1, :-2])
    ly = m - 0.5 * (p[2:, 1:-1] + p[:-2, 1:-1])
    loc = np.maximum.reduce([p[1:-1, 2:], p[1:-1, :-2], p[2:, 1:-1], p[:-2, 1:-1], m]) + 0.03

    q = b + (BAYER_CELLS - 0.5) * 0.05
    level = np.clip((np.maximum(q - BLANK, 0) / 0.5) ** 0.8 * len(RAMP), 0, len(RAMP) - 1e-3).astype(int)
    g = np.array([GI[c] for c in RAMP])[level]

    ex, ey = np.abs(gx) / loc, np.abs(gy) / loc
    edge = np.maximum(ex, ey) > 0.55
    hv = ex > 1.8 * ey
    vh = ey > 1.8 * ex
    strong = np.maximum(ex, ey) > 0.85
    g = np.where(edge & hv, np.where(gx > 0, np.where(strong, GI["["], GI["("]), np.where(strong, GI["]"], GI[")"])), g)
    g = np.where(edge & vh, np.where(gy > 0, GI["T"], GI["_"]), g)
    g = np.where(edge & ~hv & ~vh, np.where(gx * gy > 0, GI["/"], GI["\\"]), g)
    vline = (lx > 0.35 * loc) & (lx > 1.5 * np.abs(ly))
    g = np.where(vline, np.where(b > 0.55, GI["|"], np.where(b > 0.3, GI["I"], GI["l"])), g)
    hline = (ly > 0.35 * loc) & (ly > 1.5 * np.abs(lx))
    g = np.where(hline & ~vline, GI["="], g)
    g = np.where(q < BLANK, 0, g)

    # glyph colour: the cell's colour, lifted so that dim cells still read
    L = np.maximum(col @ np.array([0.299, 0.587, 0.114], np.float32), 1e-4)
    hue = 1 + (col / L[..., None] - 1) * SATURATION
    gc = np.clip(hue * (TONE_GAIN * np.clip(L, 0, 1) ** TONE_GAMMA)[..., None], 0, 1)

    cov = TILES[g].transpose(0, 2, 1, 3).reshape(ROWS * CH, COLS * CW)
    out = np.repeat(np.repeat(gc, CH, 0), CW, 1) * cov[..., None]
    return out + SCENE_BG * (1 - cov[..., None])


SCENE_BG = np.array([1, 1, 2], np.float32) / 255

# ───────────────────────── code panel ─────────────────────────
PANEL_BG = (11, 10, 17)
BAR_BG = (18, 17, 24)
BAR_LINE = (36, 34, 46)
CODE_SIZE = 16.67
CODE_X = 64              # column 0
ADV = 10                 # px per column
CLIP_X = CODE_X + 63 * ADV
LINE_H = 25.3
ACTIVE_Y = 940.7         # centre of the active line half way between two steps
NUM_RIGHT = 49
COL_IDENT = (205, 208, 222)
COL_PUNCT = (170, 172, 188)
COL_KW = (198, 174, 244)
COL_FN = (138, 176, 252)
COL_NUM = (242, 160, 138)
COL_BUILTIN = (240, 222, 186)
COL_STR = (160, 206, 140)
COL_COMMENT = (92, 94, 114)
COL_LNUM = (64, 66, 80)
COL_LNUM_ACTIVE = (84, 94, 124)
ACTIVE_BG = (30, 30, 46)
STRIPE = (98, 134, 214)
KEYWORDS = {"def", "for", "in", "if", "else", "elif", "while", "return", "lambda", "and", "or", "not",
            "import", "from", "as", "is", "break", "continue", "with", "try", "except", "pass", "global"}
BUILTINS = {"Image", "range", "max", "min", "int", "float", "tuple", "len", "np", "abs", "round",
            "enumerate", "zip", "dict", "list", "sorted"}
CONSTS = {"None", "True", "False"}
TOKEN = re.compile(r"(#.*$)|(\"[^\"]*\"|'[^']*')|(\b\d+\.?\d*(?:e-?\d+)?\b)|([A-Za-z_][A-Za-z_0-9]*)|(\s+)|(.)")


def highlight(line):
    out = []
    for m in TOKEN.finditer(line):
        com, st, num, name, ws, ch = m.groups()
        if com:
            out.append((com, COL_COMMENT))
        elif st:
            out.append((st, COL_STR))
        elif num:
            out.append((num, COL_NUM))
        elif name:
            rest = line[m.end():]
            if name in KEYWORDS:
                c = COL_KW
            elif name in CONSTS:
                c = COL_NUM
            elif name in BUILTINS:
                c = COL_BUILTIN
            elif rest.startswith("(") or re.search(r"\bdef\s+$", line[:m.start()]):
                c = COL_FN
            else:
                c = COL_IDENT
            out.append((name, c))
        elif ws:
            out.append((ws, COL_IDENT))
        else:
            out.append((ch, COL_PUNCT))
    return out


class Panel:
    STRIP_H = 32

    def __init__(self):
        with open(SRC, encoding="utf-8") as fh:
            self.lines = fh.read().split("\n")
        self.f_code = font(CODE_SIZE)
        self.f_bar = font(15.4)
        self.strips, self.nums, self.nums_active = [], [], []
        for i, line in enumerate(self.lines):
            self.strips.append(self._strip(highlight(line.rstrip())))
            self.nums.append(self._num(i + 1, COL_LNUM))
            self.nums_active.append(self._num(i + 1, COL_LNUM_ACTIVE))
        self.bar = self._bar()

    def _strip(self, toks):
        im = Image.new("RGBA", (OW, self.STRIP_H), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        col = 0
        for text, c in toks:
            for ch in text:
                if ch != " ":
                    d.text((CODE_X + col * ADV, self.STRIP_H // 2), ch, font=self.f_code, fill=c, anchor="lm")
                col += 1
        a = np.asarray(im).copy()
        a[:, CLIP_X:] = 0
        return Image.fromarray(a)

    def _num(self, n, c):
        im = Image.new("RGBA", (CODE_X, self.STRIP_H), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((NUM_RIGHT, self.STRIP_H // 2), str(n), font=self.f_code, fill=c, anchor="rm")
        return im

    def _bar(self):
        im = Image.new("RGB", (OW, BAR_Y1 - BAR_Y0), BAR_BG)
        d = ImageDraw.Draw(im)
        d.line([(0, 0), (OW, 0)], fill=BAR_LINE)
        d.line([(0, im.height - 1), (OW, im.height - 1)], fill=(26, 25, 34))
        cy = 26
        for cx, c in ((30, (255, 95, 87)), (52.5, (254, 188, 46)), (75, (40, 200, 64))):
            d.ellipse((cx - 6.5, cy - 6.5, cx + 6.5, cy + 6.5), fill=c)
        d.text((108, cy), "last_night_of_the_year.py", font=self.f_bar, fill=(222, 224, 234), anchor="lm")
        d.text((542, cy), "running", font=self.f_bar, fill=(142, 144, 156), anchor="lm")
        return im

    def render(self, f):
        im = Image.new("RGB", (OW, OH - BAR_Y1), PANEL_BG)
        y_top = BAR_Y1
        active = 4 + (f + 5) // 10
        for n in range(max(1, active - 6), min(len(self.lines), active + 16) + 1):
            yc = ACTIVE_Y + (n - 4 - f / 10.0) * LINE_H - y_top
            yi = int(round(yc)) - self.STRIP_H // 2
            if yi > im.height or yi + self.STRIP_H < -4:
                continue
            if n == active:
                band = Image.new("RGB", (OW, int(round(LINE_H))), ACTIVE_BG)
                im.paste(band, (0, int(round(yc - LINE_H / 2))))
                im.paste(Image.new("RGB", (3, int(round(LINE_H))), STRIPE), (0, int(round(yc - LINE_H / 2))))
            num = self.nums_active[n - 1] if n == active else self.nums[n - 1]
            im.paste(num, (0, yi), num)
            im.paste(self.strips[n - 1], (0, yi), self.strips[n - 1])
        a = np.asarray(im).astype(np.float32)
        y = np.arange(im.height, dtype=np.float32) + y_top
        fade = np.clip((y - BAR_Y1 + 5) / 8.0, 0, 1) * np.clip((OH - 2 - y) / 90.0, 0, 1) ** 0.9
        bg = np.array(PANEL_BG, np.float32)
        a = bg + (a - bg) * fade[:, None, None]
        return a

    def bar_frame(self, f):
        im = self.bar.copy()
        d = ImageDraw.Draw(im)
        ph = (f % 24) / 24.0
        breath = 0.62 + 0.38 * (0.5 + 0.5 * np.tanh(6 * np.cos(2 * np.pi * ph)))
        c = tuple(int(round(v * breath + BAR_BG[i] * (1 - breath))) for i, v in enumerate((74, 214, 150)))
        d.ellipse((526, 23, 532, 29), fill=c)
        rng = np.random.RandomState(f // 12 + 7)
        fps = "23.9" if rng.rand() < 0.22 else "24.0"
        d.text((700, 26), fps + " fps", font=self.f_bar, fill=(140, 142, 154), anchor="rm")
        return np.asarray(im).astype(np.float32)


def compose(scene_img, f, panel):
    out = np.empty((OH, OW, 3), np.float32)
    out[:SCENE_H] = to_ascii(scene_img) * 255
    out[BAR_Y0:BAR_Y1] = panel.bar_frame(f)
    out[BAR_Y1:] = panel.render(f)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


# ───────────────────────── output ─────────────────────────
def ffmpeg():
    exe = shutil.which("ffmpeg")
    if not exe:
        raise SystemExit("ffmpeg not found")
    return exe


def write_mp4(path, frames_iter, total):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cmd = [ffmpeg(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OW}x{OH}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "16",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i, fr in enumerate(frames_iter):
        p.stdin.write(fr.tobytes())
        if i % 48 == 0:
            print(f"  frame {i}/{total}", flush=True)
    p.stdin.close()
    if p.wait():
        raise SystemExit("ffmpeg failed")


GIF_LIMIT = 10 * 1024 * 1024


def tool(name):
    exe = os.environ.get(name.upper()) or shutil.which(name)
    if not exe:
        raise SystemExit(f"{name} not found (put it on PATH or set {name.upper()}=...)")
    return exe


def write_gif(mp4, gif):
    """gifski first; then gifsicle --lossy; then 480 px wide; then 15 and 12 fps. Never shorter."""
    import tempfile
    gifski, gifsicle = tool("gifski"), tool("gifsicle")
    with tempfile.TemporaryDirectory() as tmp:
        for width, fps in ((720, 24), (480, 24), (480, 15), (480, 12)):
            fr = os.path.join(tmp, f"{width}_{fps}")
            os.makedirs(fr)
            subprocess.run([ffmpeg(), "-v", "error", "-i", mp4, "-vf", f"fps={fps},scale={width}:-2:flags=lanczos",
                            os.path.join(fr, "f%04d.png")], check=True)
            pngs = sorted(os.listdir(fr))  # relative names: 720 full paths overflow the Windows command line
            raw = os.path.join(tmp, f"raw_{width}_{fps}.gif")
            subprocess.run([gifski, "--quiet", "--quality", "90", "--fps", str(fps), "--width", str(width),
                            "-o", raw] + pngs, check=True, cwd=fr)
            size = os.path.getsize(raw)
            print(f"  gifski {width}px {fps}fps: {size / 1e6:.1f} MB")
            if size <= GIF_LIMIT:
                shutil.copy(raw, gif)
                return
            for lossy in (30, 60, 100, 140):
                out = os.path.join(tmp, f"lossy_{width}_{fps}_{lossy}.gif")
                subprocess.run([gifsicle, "-O3", f"--lossy={lossy}", "--no-warnings", raw, "-o", out], check=True)
                size = os.path.getsize(out)
                print(f"    gifsicle -O3 --lossy={lossy}: {size / 1e6:.1f} MB")
                if size <= GIF_LIMIT:
                    shutil.copy(out, gif)
                    return
    raise SystemExit("could not get the gif under 10 MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--png", nargs="+", metavar=("DIR", "FRAME"))
    ap.add_argument("--scene", action="store_true", help="with --png: also save raw 360x400 scene")
    ap.add_argument("--out", default=os.path.join(ROOT, "assets", "last_night_of_the_year.mp4"))
    ap.add_argument("--gif", action="store_true", help="make assets/last_night_of_the_year.gif from the mp4")
    args = ap.parse_args()

    if args.gif:
        gif = os.path.splitext(args.out)[0] + ".gif"
        write_gif(args.out, gif)
        print("wrote", gif, f"{os.path.getsize(gif) / 1e6:.2f} MB")
        return

    frame, total = load_scene()
    panel = Panel()
    if args.png:
        d = args.png[0]
        os.makedirs(d, exist_ok=True)
        for f in map(int, args.png[1:]):
            s = frame(f)
            Image.fromarray(compose(s, f, panel)).save(os.path.join(d, f"o{f:03d}.png"))
            if args.scene:
                Image.fromarray(s).save(os.path.join(d, f"s{f:03d}.png"))
        return
    write_mp4(args.out, (compose(frame(f), f, panel) for f in range(total)), total)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
