"""Figure 1 (architecture overview) rebuilt at printed size: 7.0 in wide, all text >= 8 pt.
Icons are the authors' own illustrations, cropped from the sprite sheets embedded in the manuscript PDF.
The baseline-prior box shows GPT-5 only (strict zero-shot answer, no fallback).

Usage:  python analysis/make_fig1.py
Writes analysis/figures/m01_architecture.{pdf,png}; include it at \\textwidth so text prints at the sizes set here.
Font: TeX Gyre Termes if installed (apt install tex-gyre), otherwise Liberation Serif / DejaVu Serif."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "figures", "fig1_assets")    # the authors' icon sprite sheets
CORAL = os.path.join(HERE, "..", "reports", "trace_images")  # CoralVQA photos; create with: python -m coralagent.run stage IMG
OUT = os.path.join(HERE, "figures")

fams = {f.name for f in font_manager.fontManager.ttflist}
SERIF = next(f for f in ["TeX Gyre Termes", "Liberation Serif", "DejaVu Serif"] if f in fams)
plt.rcParams.update({"font.family": SERIF, "font.size": 8.5})
TITLE, BODY, SMALL = 10.5, 8.8, 8.0              # pt; nothing below 8

W, H = 7.0, 4.55
fig = plt.figure(figsize=(W, H), dpi=300)
base = fig.add_axes([0, 0, 1, 1])
base.set_xlim(0, W); base.set_ylim(0, H); base.axis("off")
INK, MUTED = "#1b1b1b", "#3d3d3d"


# ---------------------------------------------------------------- helpers
def sheet(n):
    return Image.open(os.path.join(SRC, f"sheet_{n}.png")).convert("RGBA")


def trim(im, pad=4):
    a = np.array(im)[:, :, 3]
    ys, xs = np.where(a > 10)
    return im.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), xs.max() + pad, ys.max() + pad))


def split_cols(im, n, drop_label=True):
    """Split a sheet into n icons; drop the baked-in caption under each icon."""
    a = np.array(im)[:, :, 3] > 10
    cols = np.where(a.any(0))[0]
    # find column gaps
    xs = np.arange(im.size[0])
    occupied = a.any(0)
    segs, start = [], None
    for x in xs:
        if occupied[x] and start is None:
            start = x
        if not occupied[x] and start is not None:
            segs.append((start, x)); start = None
    if start is not None:
        segs.append((start, len(xs)))
    segs = [s for s in segs if s[1] - s[0] > 25]
    # merge to n groups by largest gaps
    while len(segs) > n:
        gaps = [segs[i + 1][0] - segs[i][1] for i in range(len(segs) - 1)]
        i = int(np.argmin(gaps)); segs[i] = (segs[i][0], segs[i + 1][1]); del segs[i + 1]
    out = []
    for x0, x1 in segs:
        sub = im.crop((x0, 0, x1, im.size[1]))
        if drop_label:
            rows = np.array(sub)[:, :, 3].max(1) > 10
            runs, st = [], None
            for y, r in enumerate(rows):
                if r and st is None:
                    st = y
                if not r and st is not None:
                    runs.append((st, y)); st = None
            if st is not None:
                runs.append((st, len(rows)))
            runs = [r for r in runs if r[1] - r[0] > 4]
            if len(runs) > 1:            # last run is the caption text
                top, bot = runs[0][0], runs[-2][1]
                sub = sub.crop((0, top, sub.size[0], bot))
        out.append(trim(sub))
    return out


def place(im, cx, cy, w=None, h=None, z=5):
    iw, ih = im.size
    if w is not None and h is not None:
        s = min(w / iw, h / ih)
    elif w is not None:
        s = w / iw
    else:
        s = h / ih
    ww, hh = iw * s, ih * s
    ax = fig.add_axes([(cx - ww / 2) / W, (cy - hh / 2) / H, ww / W, hh / H], zorder=z)
    ax.imshow(im); ax.axis("off")
    return ww, hh


def box(x, y, w, h, fc, ec, lw=1.2, r=0.08, z=1):
    base.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                  zorder=z))


def text(x, y, s, size=BODY, weight="normal", ha="center", va="center", color=INK, style="normal", z=6, ls=1.15):
    base.text(x, y, s, fontsize=size, fontweight=weight, ha=ha, va=va, color=color, style=style, zorder=z,
              linespacing=ls)


def arrow(p, q, style="-|>", ls="-", color="#333333", lw=1.1, rad=0.0, z=3):
    base.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10, lw=lw, color=color, linestyle=ls,
                                   connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0))


# ---------------------------------------------------------------- icons
scope_icons = split_cols(sheet(18), 3)
robots = split_cols(sheet(30), 3)
tools = split_cols(sheet(42), 5)[:4]           # chart / bleaching tools are not part of the evaluated agent
ledger = trim(sheet(62))
g_sup, g_unsup, g_part = trim(sheet(66)), trim(sheet(70)), trim(sheet(74))
outimg = trim(sheet(78))
synth = trim(sheet(86))
gpt = trim(sheet(82))
qicon = trim(sheet(14))

# ---------------------------------------------------------------- column layout (inches)
A = (0.02, 0.80); B = (0.95, 1.08); C = (2.18, 1.80); D = (4.13, 0.86); E = (5.13, 0.98); F = (6.25, 0.73)
COL = {"scope": ("#e6f3fc", "#4fa3d8"), "prior": ("#fde8f1", "#d9578e"), "ledger": ("#eee8fb", "#7d5fd0"),
       "trace": ("#e8f6e6", "#4fa65a"), "tools": ("#e3f6f4", "#3aa596"), "synth": ("#fdf6dc", "#d8a928"),
       "guard": ("#f2f2f2", "#9a9a9a"), "out": ("#e5edfc", "#4f78d8")}

# input
_need = [os.path.join(CORAL, f) for f in ("34004160101.jpg", "37006068001.jpg", "30013056001.jpg")]
if not all(map(os.path.exists, _need)):
    raise SystemExit("Coral photos not found in reports/trace_images/. Run `python -m coralagent.run setup-images` "
                     "and then `python -m coralagent.run stage IMG` (no API calls).")
imgs = [Image.open(os.path.join(CORAL, f)).convert("RGBA") for f in ("34004160101.jpg", "37006068001.jpg", "30013056001.jpg")]
for k, im in enumerate(imgs[::-1]):
    s = min(im.size); im = im.crop((0, 0, s, s))
    place(im, A[0] + 0.33 + 0.1 * k, 3.15 - 0.1 * k, w=0.52, z=4 + k)
text(A[0] + A[1] / 2, 2.55, "Coral reef\nimage", weight="bold")
place(qicon, A[0] + A[1] / 2, 1.55, w=0.5)
text(A[0] + A[1] / 2, 1.05, "Natural-\nlanguage\nquestion", weight="bold")
jx = A[0] + A[1] + 0.03
base.plot([A[0] + A[1] - 0.05, jx], [2.95, 2.95], color="#333", lw=1.1, zorder=2)
base.plot([A[0] + A[1] - 0.05, jx], [1.55, 1.55], color="#333", lw=1.1, zorder=2)
base.plot([jx, jx], [1.55, 2.95], color="#333", lw=1.1, zorder=2)

# SCOPE
sx, sw = B
box(sx, 2.35, sw, 2.15, *COL["scope"])
text(sx + sw / 2, 4.33, "SCOPE", TITLE, "bold")
text(sx + sw / 2, 4.12, "spatial focus", SMALL, color=MUTED, style="italic")
for k, (im, lab) in enumerate(zip(scope_icons, ["Parse the\nquestion", "Select the\nregion", "Crop the\nregion"])):
    cy = 3.70 - 0.55 * k
    place(im, sx + 0.27, cy, w=0.38, h=0.42)
    text(sx + 0.50, cy, lab, SMALL, ha="left")
arrow((jx, 3.4), (sx, 3.4))
# Baseline prior
box(sx, 0.05, sw, 2.15, *COL["prior"])
text(sx + sw / 2, 1.98, "Baseline prior", TITLE, "bold")
place(gpt, sx + sw / 2, 1.38, w=0.5)
text(sx + sw / 2, 0.98, "GPT-5", BODY, "bold")
text(sx + sw / 2, 0.47, "strict zero-shot\nanswer on the\nfull image", SMALL, color=MUTED)
arrow((jx, 1.1), (sx, 1.1))
base.plot([jx, jx], [1.1, 3.4], color="#333", lw=1.1, zorder=2)

# column C
cx, cw = C
box(cx, 3.42, cw, 1.08, *COL["ledger"])
text(cx + cw / 2, 4.33, "Evidence Ledger", TITLE, "bold")
place(ledger, cx + 0.38, 3.78, w=0.56, h=0.62)
text(cx + 0.72, 3.80, "crop, prior, VQA,\ntool outputs,\nretrieved facts, caveats", SMALL, ha="left")

box(cx, 1.78, cw, 1.48, *COL["trace"])
text(cx + cw / 2, 3.08, "TRACE orchestrator", TITLE, "bold")
text(cx + cw / 2, 2.88, "GPT-5 agent, answer-type routing", SMALL, color=MUTED, style="italic")
for k, (im, lab) in enumerate(zip(robots, ["Parse", "Plan", "Execute"])):
    x = cx + 0.32 + 0.58 * k
    place(im, x, 2.37, w=0.54, h=0.62)
    text(x, 1.93, lab, BODY, "bold")

box(cx, 0.05, cw, 1.56, *COL["tools"])
text(cx + cw / 2, 1.44, "Specialist toolbox", TITLE, "bold")
for k, (im, lab) in enumerate(zip(tools, ["Focused\nVQA", "Genus\nID", "Morphology\nsummary", "Coral\nknowledge"])):
    col, row = k % 2, k // 2
    x = cx + 0.04 + 0.94 * col
    y = 0.95 - 0.55 * row
    place(im, x + 0.16, y, w=0.28, h=0.36)
    text(x + 0.33, y, lab, SMALL, ha="left")
# arrows inside C
for xo in (-0.25, 0.25):
    pass
mid = cx + cw / 2
arrow((mid - 0.25, 3.26), (mid - 0.25, 3.42)); arrow((mid + 0.25, 3.42), (mid + 0.25, 3.26))
arrow((mid - 0.25, 1.78), (mid - 0.25, 1.61)); arrow((mid + 0.25, 1.61), (mid + 0.25, 1.78))
arrow((sx + sw, 3.4), (cx, 2.75))
arrow((sx + sw, 1.1), (cx, 2.15))

# synthesis
dx, dw = D
box(dx, 1.30, dw, 2.15, *COL["synth"])
text(dx + dw / 2, 3.17, "Answer\nsynthesis", TITLE, "bold")
place(synth, dx + dw / 2, 2.43, w=0.72, h=0.62)
text(dx + dw / 2, 1.72, "type-constrained\narbitration", SMALL, color=MUTED)
arrow((cx + cw, 2.5), (dx, 2.5))

# GUARD
ex, ew = E
box(ex, 0.05, ew, 4.45, *COL["guard"])
text(ex + ew / 2, 4.30, "GUARD", TITLE, "bold")
text(ex + ew / 2, 4.08, "Grok-4.3 verifier", SMALL, color=MUTED, style="italic")
cards = [(g_sup, "Supported", "accept", ("#e4f4e2", "#3c9a46")),
         (g_part, "Partial", "bounded repair", ("#fdecd8", "#e08a2a")),
         (g_unsup, "Unsupported", "repair, or keep a\nprotected answer", ("#fbe3e3", "#d04a4a"))]
for k, (im, t1, t2, (fc, ec)) in enumerate(cards):
    y0 = 2.72 - 1.3 * k
    box(ex + 0.06, y0, ew - 0.12, 1.2, fc, ec, lw=1.1, r=0.06, z=2)
    place(im, ex + ew / 2, y0 + 0.78, w=ew - 0.22, h=0.56)
    text(ex + ew / 2, y0 + 0.37, t1, BODY, "bold")
    text(ex + ew / 2, y0 + 0.17 if "\n" not in t2 else y0 + 0.13, t2, SMALL, color=MUTED)
arrow((dx + dw, 2.5), (ex, 2.5))
# repair loop
arrow((ex, 1.05), (dx + dw / 2, 1.30), ls=(0, (3, 2)), rad=-0.25)
text(ex - 0.08, 0.98, "repair", SMALL, ha="right", style="italic", color=MUTED)

# output
fx, fw = F
box(fx, 1.30, fw, 2.15, *COL["out"])
text(fx + fw / 2, 3.17, "Evidence-\ngrounded\noutput", TITLE - 0.5, "bold", ls=1.05)
place(outimg, fx + fw / 2, 2.32, w=0.64, h=0.6)
text(fx + fw / 2, 1.66, "answer,\ntrace,\nverdict", SMALL, color=MUTED)
arrow((ex + ew, 2.5), (fx, 2.5))

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"m01_architecture.{ext}"), dpi=300)
print("font", SERIF)
