"""Shared Matplotlib style and save helpers for the paper figures."""

from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

# Refined academic color palette
PALETTE = {
    "gray": "#6C7A89",
    "blue": "#2B6CB0",
    "red": "#C53030",
    "orange": "#D97706",
    "green": "#2F855A",
    "purple": "#6B46C1",
}

# Reference scales for converting the simulation outputs to physical units
L_REF_M = 1000.0
T_REF_S = 10.0
M_REF_T = 100.0        # 100,000 kg = 100 t
V_REF_MPS = 100.0
F_REF_MN = 1.0         # 1,000,000 N = 1 MN
OMEGA_REF = 0.1        # 1 / T_REF_S
ALPHA_REF = 0.01       # 1 / T_REF_S^2


def apply_pub_style() -> None:
    """Apply uniform publication-grade typography and fine line weights."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "SimSun"],
        "mathtext.fontset": "stix",
        "font.weight": "normal",
        "axes.labelweight": "normal",
        "axes.titleweight": "normal",
        "axes.unicode_minus": False,
        "axes.linewidth": 0.85,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.labelsize": 12.0,
        "ytick.labelsize": 12.0,
        "axes.labelsize": 13.5,
        "axes.titlesize": 13.0,
        "legend.fontsize": 10.0,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#D0D7DE",
        "grid.color": "#DCE2E8",
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.75,
        "lines.linewidth": 1.25,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })


def save_figure(
    fig: plt.Figure,
    fig_dir: Path,
    stem: str,
    dpi: int = 300,
    tight: bool = True,
) -> tuple[Path, Path]:
    """Save a figure as both 300-DPI PNG and vector PDF."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_path = fig_dir / f"{stem}.png"
    pdf_path = fig_dir / f"{stem}.pdf"
    bbox = "tight" if tight else None
    fig.savefig(png_path, dpi=dpi, bbox_inches=bbox)
    fig.savefig(pdf_path, bbox_inches=bbox)
    plt.close(fig)
    return png_path, pdf_path
