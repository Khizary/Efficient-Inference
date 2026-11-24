"""Shared helpers for report tables/figures (static PDFs, run locally on CPU from results/).

Categorical slots follow the validated reference palette order (same as our PA3 figures); every method keeps its
colour in every figure, and lines also differ by style/marker so identity never relies on colour alone.
"""
import gzip
import csv
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = os.environ.get("PA4_RESULTS", "results")
FIG = f"{R}/figures"
TAB = f"{R}/tables"
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

INK, INK2, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1)), "-", "--"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
SEQ = "Blues"  # sequential single-hue ramp for heatmaps

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": NEUTRAL, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def style(i):
    return dict(color=SLOTS[i % 8], linestyle=STYLES[i % 8], marker=MARKERS[i % 8], markersize=4)


def jl(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def jd(p):
    op = gzip.open if str(p).endswith(".gz") else open
    with op(p, "rt") as f:
        return json.load(f)


def exists(p):
    return os.path.exists(p)


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.pdf")
    fig.savefig(f"{FIG}/{name}.png", dpi=200)
    plt.close(fig)


def write_table(rows, cols, name, fmt=None, header=None):
    """csv (full precision) + a booktabs LaTeX body for the report"""
    fmt = fmt or {}
    with open(f"{TAB}/{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow(["" if r.get(c) is None else r.get(c) for c in cols])

    def cell(c, v):
        if v is None or v == "" or (isinstance(v, float) and np.isnan(v)):
            return "--"
        return fmt[c](v) if c in fmt else (f"{v:.3f}" if isinstance(v, float) else str(v))

    def numeric(c):
        vals = [r.get(c) for r in rows if r.get(c) not in (None, "")]
        return bool(vals) and all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in vals)

    spec = "".join("r" if numeric(c) else "l" for c in cols)
    with open(f"{TAB}/{name}.tex", "w") as f:
        f.write(f"\\begin{{tabular}}{{{spec}}}\n")
        f.write("\\toprule\n" + " & ".join((header or {}).get(c, c).replace("_", "\\_").replace("%", "\\%") for c in cols) + " \\\\\n\\midrule\n")
        for r in rows:
            f.write(" & ".join(cell(c, r.get(c)).replace("_", "\\_").replace("%", "\\%") for c in cols) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def wjson(obj, name):
    with open(f"{TAB}/{name}.json", "w") as f:
        json.dump(obj, f, indent=2, default=float)


def boot_ci(fn, n, B=2000, seed=6304):
    """percentile 95% CI of fn(idx) over B resamples of n paired units"""
    rng = np.random.default_rng(seed)
    vals = np.array([fn(rng.integers(0, n, n)) for _ in range(B)])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def pm(x, lo, hi, d=2, scale=1.0):
    return f"{x * scale:+.{d}f} [{lo * scale:+.{d}f}, {hi * scale:+.{d}f}]"
