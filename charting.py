"""Local chart rendering for the Analyst agent — no API, no cost.

The analyst may end its reply with one fenced ```chart JSON spec; `parse_block`
pulls that spec out of the text and `render` draws it with matplotlib (Agg,
fully offline) returning PNG bytes for the bot to send as a photo.

Everything fails soft: a malformed spec or a drawing error returns None so the
chat text is always delivered regardless.
"""

import io
import json
import re

import matplotlib

matplotlib.use("Agg")  # no display needed — must precede pyplot import
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

CHART_BLOCK = re.compile(r"```chart[ \t]*\r?\n(.*?)```", re.S)
TYPES = ("bar", "hbar", "line", "donut", "kpi")

W, H, DPI = 1600, 900, 150

BG = "#FFFFFF"
TEXT = "#1B1F2A"
MUTED = "#6B7280"
FOOT = "#9AA1B0"
GRID = "#E6E9F0"
ACCENT = "#4F8EF7"
ACCENT_2 = "#7C5CFF"
UP = "#16A34A"
DOWN = "#DC2626"
PALETTE = ["#4F8EF7", "#7C5CFF", "#22C55E", "#F59E0B", "#EF4444", "#06B6D4", "#EC4899", "#84CC16"]


def parse_block(text: str):
    """Split a chart spec out of an answer. Returns (clean_text, spec|None).

    The block is always stripped from the text; spec is None when it is
    missing, malformed, or declares an unknown chart type.
    """
    m = CHART_BLOCK.search(text)
    if not m:
        return text, None
    clean = (text[: m.start()] + text[m.end() :]).strip()
    try:
        spec = json.loads(m.group(1))
    except (ValueError, TypeError):
        return clean, None
    if not isinstance(spec, dict) or spec.get("type") not in TYPES:
        return clean, None
    return clean, spec


def caption(spec: dict) -> str:
    return str(spec.get("title") or "").strip()[:120]


def render(spec: dict) -> bytes | None:
    """Draw the spec as a PNG. Returns None on any failure."""
    try:
        kind = spec.get("type")
        if kind == "kpi":
            fig = _kpi(spec)
        elif kind == "bar":
            fig = _bar(spec, horizontal=False)
        elif kind == "hbar":
            fig = _bar(spec, horizontal=True)
        elif kind == "line":
            fig = _line(spec)
        elif kind == "donut":
            fig = _donut(spec)
        else:
            return None
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=DPI, facecolor=BG)
        plt.close(fig)
        return buf.getvalue()
    except Exception:
        return None


# ---------------------------------------------------------------- helpers


def _fmt(v) -> str:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    a = abs(v)
    if a >= 1_000_000:
        return f"{v / 1_000_000:.1f}M"
    if a >= 1_000:
        return f"{v / 1_000:.1f}K"
    if v == int(v):
        return str(int(v))
    return f"{v:.1f}"


def _series(spec: dict, max_points: int, sort: bool = False, reverse: bool = False):
    labels = [str(x) for x in (spec.get("labels") or [])]
    values = []
    for v in spec.get("values") or []:
        try:
            values.append(float(v))
        except (TypeError, ValueError):
            values.append(0.0)
    n = min(len(labels), len(values))
    if n == 0:
        raise ValueError("empty series")
    labels, values = labels[:n], values[:n]
    if sort:
        pairs = sorted(zip(labels, values), key=lambda p: p[1], reverse=True)[:max_points]
        labels = [p[0] for p in pairs]
        values = [p[1] for p in pairs]
        if reverse:  # barh draws bottom-up: smallest first puts largest on top
            labels, values = labels[::-1], values[::-1]
    elif n > max_points:  # keep the shape, thin the labels
        step = -(-n // max_points)  # ceil
        labels, values = labels[::step], values[::step]
    return labels, values


def _figure():
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    return fig


def _header(spec: dict) -> str:
    title = str(spec.get("title") or "").strip()
    sub = str(spec.get("subtitle") or "").strip()
    foot = str(spec.get("footnote") or "").strip()
    fig = _figure()
    if title:
        fig.text(0.055, 0.94, title, fontsize=27, fontweight="bold", color=TEXT, ha="left", va="top")
    if sub:
        fig.text(0.055, 0.855, sub, fontsize=15, color=MUTED, ha="left", va="top")
    if foot:
        fig.text(0.055, 0.045, foot, fontsize=12, color=FOOT, ha="left", va="bottom")
    return fig


def _axes(fig, left=0.06, bottom=0.17, width=0.885, height=0.62):
    ax = fig.add_axes([left, bottom, width, height])
    ax.set_facecolor(BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=13)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    return ax


# ---------------------------------------------------------------- chart types


def _bar(spec: dict, horizontal: bool = False):
    if horizontal:
        labels, values = _series(spec, 8, sort=True, reverse=True)
        fig = _header(spec)
        ax = fig.add_axes([0.17, 0.13, 0.77, 0.68])
        ax.set_facecolor(BG)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=14)
        ax.grid(axis="x", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        bars = ax.barh(labels, values, color=ACCENT, height=0.62)
        ax.bar_label(bars, labels=[_fmt(v) for v in values], padding=6, fontsize=13, color=TEXT)
        ax.set_xlim(0, max(values) * 1.15)
    else:
        labels, values = _series(spec, 8, sort=True)
        fig = _header(spec)
        ax = _axes(fig)
        bars = ax.bar(labels, values, color=ACCENT, width=0.6)
        ax.bar_label(bars, labels=[_fmt(v) for v in values], padding=4, fontsize=13, color=TEXT)
        ax.set_ylim(0, max(values) * 1.18)
        ax.tick_params(axis="x", labelsize=13)
    y_label = str(spec.get("y_label") or "").strip()
    if y_label:
        ax.set_ylabel(y_label, fontsize=13, color=MUTED)
    return fig


def _line(spec: dict):
    labels, values = _series(spec, 60)
    longest = max(len(str(l)) for l in labels)
    rot, ha, bottom = (30, "right", 0.25) if longest > 12 else (0, "center", 0.19)
    fig = _header(spec)
    ax = _axes(fig, left=0.085 if rot else 0.065, bottom=bottom, height=0.79 - bottom)
    x = list(range(len(values)))
    ax.plot(x, values, color=ACCENT, linewidth=3, marker="o", markersize=5, markerfacecolor=ACCENT_2)
    ax.fill_between(x, values, color=ACCENT, alpha=0.10)
    ax.annotate(_fmt(values[-1]), (x[-1], values[-1]), textcoords="offset points",
                xytext=(8, 8), fontsize=14, fontweight="bold", color=TEXT)
    step = max(1, -(-len(labels) // 9))  # at most ~9 x labels
    ax.set_xticks(x[::step])
    ax.set_xticklabels([labels[i] for i in x[::step]], rotation=rot, ha=ha, fontsize=12)
    ax.set_xlim(-0.5, len(values) - 0.5)
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.15 or abs(hi) * 0.1 or 1
    ax.set_ylim(lo - pad, hi + pad)
    y_label = str(spec.get("y_label") or "").strip()
    if y_label:
        ax.set_ylabel(y_label, fontsize=13, color=MUTED)
    return fig


def _donut(spec: dict):
    labels, values = _series(spec, 8, sort=True)
    if any(v < 0 for v in values):
        raise ValueError("donut needs non-negative values")
    if sum(values) == 0:
        raise ValueError("donut of zeros")
    fig = _header(spec)
    ax = fig.add_axes([0.30, 0.12, 0.40, 0.66])
    wedges, _, autotexts = ax.pie(
        values,
        colors=PALETTE,
        autopct="%1.0f%%",
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.42, edgecolor=BG, linewidth=2),
        pctdistance=0.79,
        textprops=dict(fontsize=13, color="white", fontweight="bold"),
    )
    ax.text(0, 0.06, _fmt(sum(values)), ha="center", va="center", fontsize=24, fontweight="bold", color=TEXT)
    ax.text(0, -0.16, str(spec.get("y_label") or "cəmi"), ha="center", va="center", fontsize=13, color=MUTED)
    ax.legend(
        wedges,
        [f"{lab} · {_fmt(val)}" for lab, val in zip(labels, values)],
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        fontsize=14,
        labelcolor=TEXT,
    )
    return fig


def _kpi(spec: dict):
    kpis = spec.get("kpis") or []
    if not isinstance(kpis, list) or not kpis:
        raise ValueError("kpi needs a kpis list")
    kpis = [k for k in kpis if isinstance(k, dict)][:4]
    if not kpis:
        raise ValueError("kpi needs objects")
    fig = _header(spec)

    n = len(kpis)
    gap = 0.022
    width = (0.89 - gap * (n - 1)) / n
    y0, height = 0.16, 0.60
    for i, k in enumerate(kpis):
        x0 = 0.055 + i * (width + gap)
        ax = fig.add_axes([x0, y0, width, height])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(
            FancyBboxPatch(
                (0.01, 0.02), 0.98, 0.96,
                boxstyle="round,pad=0.005,rounding_size=0.06",
                linewidth=1.5, edgecolor=GRID, facecolor="#F8FAFF",
            )
        )
        label = str(k.get("label") or "").strip()[:34]
        value = str(k.get("value") or "").strip()[:14]
        delta = str(k.get("delta") or "").strip()[:10]
        ax.text(0.5, 0.74, label, ha="center", va="center", fontsize=15, color=MUTED)
        vsize = 40 if n <= 2 else (33 if n == 3 else 27)
        ax.text(0.5, 0.44, value, ha="center", va="center", fontsize=vsize, fontweight="bold", color=TEXT)
        if delta:
            up = delta.lstrip().startswith(("+", "▲"))
            ax.text(
                0.5, 0.17, delta, ha="center", va="center", fontsize=17,
                fontweight="bold", color=UP if up else DOWN,
            )
    return fig
