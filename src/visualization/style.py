"""
Shared matplotlib style constants for all Phase 5 paper figures.

Design: dark-themed, print-quality (300 DPI), consistent color palette.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl

# ── Color Palette ────────────────────────────────────────────────────────────
BG          = "#0d1117"       # Figure background
PANEL_BG    = "#161b22"       # Axes background
GRID        = "#21262d"       # Grid lines
TEXT        = "#e6edf3"       # Primary text
TEXT_DIM    = "#8b949e"       # Muted labels / ticks

QUANTUM     = "#00d4ff"       # Quantum τ_q signal (cyan)
CLASSICAL   = "#ff9500"       # Classical τ_C signal (amber)
CRASH_BAND  = "#ff3b3b"       # Crash shading fill
CRASH_LINE  = "#ff6b6b"       # Crash boundary lines
ENSEMBLE    = "#7ee787"       # Ensemble / positive result (green)
ACCENT      = "#f78166"       # Accent / warning color (coral)

PALETTE = [QUANTUM, CLASSICAL, ENSEMBLE, ACCENT, "#d2a8ff", "#ffa657", "#79c0ff"]

# ── Typography ───────────────────────────────────────────────────────────────
FONT_FAMILY  = "DejaVu Sans"
TITLE_SIZE   = 14
LABEL_SIZE   = 11
TICK_SIZE    = 9
LEGEND_SIZE  = 9
ANNOT_SIZE   = 8

# ── Figure Dimensions ────────────────────────────────────────────────────────
DPI          = 300
SINGLE_W     = 8.0   # Single-column figure width (inches)
DOUBLE_W     = 14.0  # Two-column / wide figure
SINGLE_H     = 4.5
DOUBLE_H     = 8.0

# ── Named Crisis Events ──────────────────────────────────────────────────────
CRISES = [
    {"name": "Euro Debt",        "start": "2011-07-01", "end": "2011-12-31", "color": "#ff6b6b"},
    {"name": "China Devaluation","start": "2015-06-01", "end": "2016-02-28", "color": "#ffa657"},
    {"name": "Demonetisation",   "start": "2016-11-01", "end": "2017-02-28", "color": "#d2a8ff"},
    {"name": "IL&FS Default",    "start": "2018-08-01", "end": "2019-01-31", "color": "#79c0ff"},
    {"name": "COVID-19",         "start": "2020-02-01", "end": "2020-06-30", "color": "#ff3b3b"},
    {"name": "Russia-Ukraine",   "start": "2022-01-01", "end": "2022-04-30", "color": "#f78166"},
    {"name": "Rate Shock",       "start": "2022-05-01", "end": "2022-10-31", "color": "#ffa657"},
]


def apply_dark_theme():
    """Apply the shared dark theme to matplotlib globally."""
    mpl.rcParams.update({
        # Figure
        "figure.facecolor":      BG,
        "figure.dpi":            DPI,
        "savefig.facecolor":     BG,
        "savefig.bbox":          "tight",
        "savefig.dpi":           DPI,
        # Axes
        "axes.facecolor":        PANEL_BG,
        "axes.edgecolor":        GRID,
        "axes.labelcolor":       TEXT,
        "axes.titlecolor":       TEXT,
        "axes.labelsize":        LABEL_SIZE,
        "axes.titlesize":        TITLE_SIZE,
        "axes.grid":             True,
        "axes.spines.top":       False,
        "axes.spines.right":     False,
        # Grid
        "grid.color":            GRID,
        "grid.linewidth":        0.6,
        "grid.alpha":            0.7,
        # Ticks
        "xtick.color":           TEXT_DIM,
        "ytick.color":           TEXT_DIM,
        "xtick.labelsize":       TICK_SIZE,
        "ytick.labelsize":       TICK_SIZE,
        # Legend
        "legend.facecolor":      PANEL_BG,
        "legend.edgecolor":      GRID,
        "legend.labelcolor":     TEXT,
        "legend.fontsize":       LEGEND_SIZE,
        # Lines
        "lines.linewidth":       1.8,
        "lines.antialiased":     True,
        # Font
        "font.family":           FONT_FAMILY,
        "text.color":            TEXT,
    })


def shade_crashes(ax, crash_labels, alpha=0.18, label="_nolegend_"):
    """Shade crash periods on an axes object."""
    import pandas as pd
    import numpy as np

    if crash_labels is None or len(crash_labels) == 0:
        return

    # Find contiguous crash segments
    in_crash = False
    start = None
    for date, val in crash_labels.items():
        if val == 1 and not in_crash:
            start = date
            in_crash = True
        elif val == 0 and in_crash:
            ax.axvspan(start, date, color=CRASH_BAND, alpha=alpha, label=label, zorder=0)
            in_crash = False
            label = "_nolegend_"
    if in_crash and start is not None:
        ax.axvspan(start, crash_labels.index[-1], color=CRASH_BAND,
                   alpha=alpha, label=label, zorder=0)


def add_crisis_labels(ax, y_pos=None, fontsize=7):
    """Add named crisis text annotations at the top of an axes."""
    import pandas as pd
    for crisis in CRISES:
        mid = pd.Timestamp(crisis["start"]) + (
            pd.Timestamp(crisis["end"]) - pd.Timestamp(crisis["start"])
        ) / 2
        ylim = ax.get_ylim()
        y = y_pos if y_pos is not None else ylim[1] * 0.97
        ax.text(
            mid, y, crisis["name"],
            fontsize=fontsize, color=TEXT_DIM, ha="center", va="top",
            rotation=90, rotation_mode="anchor",
            bbox=dict(boxstyle="round,pad=0.1", fc=BG, ec="none", alpha=0.7),
        )
