"""Matplotlib band diagrams: (a) isolated bands vs RHE, (b) dark equilibrium with correct
Fermi-level alignment and parabolic band bending, (c) carrier pathways under illumination.

Works with any matplotlib Figure (GUI embedding or headless saving)."""
from __future__ import annotations

import logging
from typing import Optional, Sequence

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from .materials import Material
from .physics import band_profile
from .screening import check_chain
from .targets import REFERENCE_LINES, ApplicationTarget, resolve_target

PALETTE = ["#0057ff", "#9c27ff", "#ff1744", "#ff7a00", "#00a5a5", "#e91e8c"]      # bright, saturated outlines / text
LIGHT = ["#cfe0ff", "#ecd2ff", "#ffd0d8", "#ffe0bd", "#c2efef", "#fcd2e8"]        # matching light fills
EF_COLOR = "#00a651"            # Fermi level
RED_COLOR = "#d50032"           # reduction requirement
OX_COLOR = "#00843d"            # oxidation requirement
REF_COLOR = "#455a64"           # reference redox couples
_WHITE = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)


_SCALE = 1.0


class _NoBoldWarning(logging.Filter):
    def filter(self, record):
        return "Failed to find font weight" not in record.getMessage()


def _f(x: float) -> float:
    """Font size scaled to the figure width."""
    return x * _SCALE


def _tgt(t):
    return resolve_target(t) if isinstance(t, str) else t


def _spread(items, min_sep):
    """Move label positions apart (items = [(y, text, colour)] sorted by y) so that neighbours are >= min_sep apart."""
    items = sorted(items, key=lambda r: r[0])
    ys = [r[0] for r in items]
    for k in range(1, len(ys)):
        ys[k] = max(ys[k], ys[k - 1] + min_sep)
    shift = (sum(ys) - sum(r[0] for r in items)) / max(len(ys), 1)          # keep the group centred on the true levels
    return [(y - shift, r[1], r[2], r[0]) for y, r in zip(ys, items)]


def _panel_isolated(ax, mats, tgt: Optional[ApplicationTarget]):
    from matplotlib.patches import Rectangle
    n = len(mats)
    fs = _f(10 if n <= 2 else 9 if n == 3 else 8.5)
    half = 0.31
    ys = [m.cb_rhe for m in mats] + [m.vb_rhe for m in mats]
    top, bottom = min(ys), max(ys)
    span = max(bottom - top, 1.0)
    ax.set_ylim(bottom + 0.20 * span + 0.45, top - 0.16 * span - 0.65 - (0.14 * span if n >= 3 else 0))
    right = n - 0.5
    ax.set_xlim(-0.55, right + 1.55)
    # requirement lines and reference couples (labels collected, then spread in the right margin)
    labels = []
    if tgt:
        for lv, nm, c in ((tgt.reduction, tgt.red_name, RED_COLOR), (tgt.oxidation, tgt.ox_name, OX_COLOR)):
            if lv is not None:
                ax.axhline(lv, color=c, ls="--", lw=2.0, zorder=2)
                labels.append((lv, f"{nm}  {lv:+.2f} V", c))
    for pot, nm in REFERENCE_LINES:
        ax.axhline(pot, color="#90a4ae", ls=":", lw=1.0, zorder=0)
        if not any(abs(pot - r[0]) < 0.22 for r in labels):
            labels.append((pot, f"{nm}  {pot:+.2f} V", REF_COLOR))
    for y, text, c, y0 in _spread(labels, 0.26 * span / 4 + 0.12):
        ax.text(right + 0.06, y, text, fontsize=_f(8.5), va="center", ha="left", color=c, fontweight="bold",
                bbox=_WHITE, zorder=9, clip_on=False)
    for i, m in enumerate(mats):
        col, fill = PALETTE[i % 6], LIGHT[i % 6]
        ax.add_patch(Rectangle((i - half, m.cb_rhe), 2 * half, m.vb_rhe - m.cb_rhe, fc=fill, ec=col, lw=2.6, zorder=3))
        ax.plot([i - half, i + half], [m.fermi_rhe] * 2, color=EF_COLOR, ls="--", lw=2.4, zorder=5)
        ax.text(i - half - 0.03, m.fermi_rhe, "E$_F$" + ("?" if m.fermi_estimated else ""), ha="right", va="center", fontsize=fs,
                fontweight="bold", color=EF_COLOR, zorder=7, bbox=_WHITE)          # tag in the gap left of the bar
        # above the bar: formula (staggered for neighbours) and CB potential; below: VB potential and gap
        row = 0 if (n < 3 or i % 2 == 0) else 1
        ax.annotate(f"CB {m.cb_rhe:+.2f}", (i, m.cb_rhe), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=fs, fontweight="bold", color=col, zorder=6, bbox=_WHITE)
        ax.annotate(m.formula, (i, m.cb_rhe), xytext=(0, 4 + (fs + 4) * (1 + row)), textcoords="offset points", ha="center",
                    va="bottom", fontsize=fs * 1.1, fontweight="bold", color="black", zorder=6, bbox=_WHITE)
        ax.annotate(f"VB {m.vb_rhe:+.2f}", (i, m.vb_rhe), xytext=(0, -4), textcoords="offset points", ha="center", va="top",
                    fontsize=fs, fontweight="bold", color=col, zorder=6, bbox=_WHITE)
        ax.annotate(f"Eg {m.gap:.2f} eV", (i, m.vb_rhe), xytext=(0, -4 - (fs + 3)), textcoords="offset points", ha="center",
                    va="top", fontsize=fs, fontweight="bold", color="#263238", zorder=6)
    ax.set_xticks([])
    ax.set_ylabel("Potential (V vs RHE)", fontsize=_f(9), fontweight="bold")
    ax.set_title("(a) isolated materials", fontsize=_f(10), fontweight="bold")
    ax.tick_params(labelsize=_f(8))


def _draw_bands(ax, prof, mats, alpha=0.35):
    for i, (x, cb, vb) in enumerate(zip(prof["x"], prof["cb"], prof["vb"])):
        ax.fill_between(x, vb, cb, color=LIGHT[i % 6], alpha=alpha + 0.3, zorder=1)
        ax.plot(x, cb, color=PALETTE[i % 6], lw=2.8, zorder=3)
        ax.plot(x, vb, color=PALETTE[i % 6], lw=2.8, zorder=3)
    ax.axhline(0, color=EF_COLOR, ls="--", lw=2.2, zorder=4)
    ax.text(prof["x"][0][0], -0.06, " E$_F$ (common)", color=EF_COLOR, fontsize=_f(8.5), fontweight="bold", va="top", ha="left",
            bbox=_WHITE, zorder=8)
    for xi in prof["x_interfaces"]:
        ax.axvline(xi, color="#7f8c8d", ls=":", lw=0.9)
    centers = [(r["x0"] + r["x1"]) / 2 for r in prof["regions"]]
    ax.set_xticks(centers)
    ax.set_xticklabels([m.formula for m in mats], fontsize=_f(9), fontweight="bold")
    ax.set_xlabel("position (nm, bulk length schematic)", fontsize=_f(8.5), fontweight="bold")
    ax.set_ylabel("E - E$_F$ (eV, up = higher energy)", fontsize=_f(9), fontweight="bold")
    ax.tick_params(labelsize=_f(7))


def _edge_at(prof, k, side):
    """(x, cb, vb) of the left (side=0) or right (side=1) material exactly at interface k."""
    idx = k + side
    x, cb, vb = prof["x"][idx], prof["cb"][idx], prof["vb"][idx]
    j = -1 if side == 0 else 0
    return x[j], cb[j], vb[j]


def _panel_equilibrium(ax, prof, mats):
    _draw_bands(ax, prof, mats)
    vac = np.concatenate(prof["vac"]); xv = np.concatenate(prof["x"])
    ax.plot(xv, vac, color="#95a5a6", lw=0.9, ls="-.", zorder=2, label="E$_{vac}$ (continuous)", clip_on=True)
    ax.legend(loc="lower right", frameon=False, prop={"weight": "bold", "size": _f(8)})
    for k, itf in enumerate(prof["interfaces"]):
        xi = prof["x_interfaces"][k]
        wl = itf.w_donor_nm if itf.donor is itf.a else itf.w_acceptor_nm
        wr = itf.w_acceptor_nm if itf.donor is itf.a else itf.w_donor_nm
        ax.axvspan(xi - wl, xi, color="#e74c3c" if itf.donor is itf.a else "#2980b9", alpha=0.10, zorder=0)
        ax.axvspan(xi, xi + wr, color="#2980b9" if itf.donor is itf.a else "#e74c3c", alpha=0.10, zorder=0)
        xl, cbl, vbl = _edge_at(prof, k, 0); xr, cbr, vbr = _edge_at(prof, k, 1)
        mid = (min(cbl, cbr) + max(vbl, vbr)) / 2
        pos_x = xi - wl / 2 if itf.donor is itf.a else xi + wr / 2
        neg_x = xi + wr / 2 if itf.donor is itf.a else xi - wl / 2
        ax.text(pos_x, mid, "⊕", ha="center", va="center", fontsize=_f(17), color="#ff1744", zorder=6, fontweight="bold")
        ax.text(neg_x, mid, "⊖", ha="center", va="center", fontsize=_f(17), color="#0057ff", zorder=6, fontweight="bold")
        src, dst = (pos_x, neg_x)
        ax.annotate("", xy=(dst, mid - 0.35), xytext=(src, mid - 0.35),
                    arrowprops=dict(arrowstyle="-|>", color="#7b1fa2", lw=2.4), zorder=6)
        ax.text((src + dst) / 2, mid - 0.40, f"IEF{k + 1}\n{itf.e_field_v_per_nm:.3f} V/nm", ha="center", va="top",
                fontsize=_f(8), fontweight="bold", color="#7b1fa2", bbox=_WHITE, zorder=8)
        ax.text(xi, max(cbl, cbr) + 0.14 + 0.62 * (k % 2),
                f"V$_{{bi}}$ = {itf.v_bi:.2f} eV, bends {itf.bend_total:.2f} eV ({itf.extent:.0%})\nW = {itf.w_donor_nm:.0f} / {itf.w_acceptor_nm:.0f} nm"
                + ("  (partial)" if itf.fully_depleted else ""), ha="center", va="bottom", fontsize=_f(8), fontweight="bold",
                color="#37474f", bbox=_WHITE, zorder=8)
    ymin = min(np.min(v) for v in prof["vb"]); ymax = max(np.max(c) for c in prof["cb"])
    ax.set_ylim(ymin - 1.0, ymax + 1.5)
    ax.set_title("(b) dark equilibrium:\ncommon E$_F$, band bending, IEF", fontsize=_f(10), fontweight="bold")


def _panel_light(ax, prof, mats, scheme, tgt, check):
    _draw_bands(ax, prof, mats, alpha=0.0)
    n = len(mats)
    for i, r in enumerate(prof["regions"]):
        xc = (r["x0"] + r["x1"]) / 2
        j = len(prof["x"][i]) // 2
        cb, vb = prof["cb"][i][j], prof["vb"][i][j]
        ax.annotate("", xy=(xc, cb), xytext=(xc, vb), arrowprops=dict(arrowstyle="-|>", color="#ffb300", lw=2.8), zorder=5)
        ax.text(xc + 0.03 * prof["x"][-1][-1], vb + 0.25 * (cb - vb), "hν", color="#e69500", fontsize=_f(11), fontweight="bold")
        ax.text(xc - 0.02 * prof["x"][-1][-1], cb + 0.05, "e⁻", color="#0057ff", fontsize=_f(11), fontweight="bold", ha="center", va="bottom")
        ax.text(xc - 0.02 * prof["x"][-1][-1], vb - 0.05, "h⁺", color="#ff1744", fontsize=_f(11), fontweight="bold", ha="center", va="top")
    for k, itf in enumerate(prof["interfaces"]):
        xl, cbl, vbl = _edge_at(prof, k, 0); xr, cbr, vbr = _edge_at(prof, k, 1)
        # (left = higher band H, right = lower band L)
        if scheme == "Type-II":
            ax.annotate("", xy=(xr + 2, cbr), xytext=(xl - 2, cbl), arrowprops=dict(arrowstyle="-|>", color="#0057ff", lw=2.4,
                                                                                  connectionstyle="arc3,rad=0.25"), zorder=6)
            ax.annotate("", xy=(xl - 2, vbl), xytext=(xr + 2, vbr), arrowprops=dict(arrowstyle="-|>", color="#ff1744", lw=2.4,
                                                                                  connectionstyle="arc3,rad=0.25"), zorder=6)
        elif scheme == "S-scheme":
            ax.annotate("", xy=(xl - 1, vbl), xytext=(xr + 1, cbr),
                        arrowprops=dict(arrowstyle="-|>", color="#ff6d00", lw=2.8, ls="--"), zorder=7)
            ax.text((xl + xr) / 2, (cbr + vbl) / 2 + 0.12, "e⁻ + h⁺\nrecombine", ha="center", va="bottom", fontsize=_f(8), fontweight="bold", color="#e65100", zorder=8, bbox=_WHITE)
        else:  # Z-scheme
            med = (cbr + vbl) / 2
            nm = check.mediators[0] if check.mediators else "mediator"
            ax.plot([xl - 6, xr + 6], [med, med], color="#e67e22", ls="--", lw=1.5, zorder=6)
            ax.text((xl + xr) / 2, med + 0.05, nm, ha="center", va="bottom", fontsize=_f(8), fontweight="bold", color="#e65100", bbox=_WHITE)
            ax.annotate("", xy=(xl, med), xytext=(xr, cbr), arrowprops=dict(arrowstyle="-|>", color="#e67e22", lw=1.6), zorder=7)
            ax.annotate("", xy=(xl, vbl), xytext=(xl, med), arrowprops=dict(arrowstyle="-|>", color="#e67e22", lw=1.6), zorder=7)
    first, last = prof["regions"][0], prof["regions"][-1]
    # surviving carriers
    if scheme == "Type-II":
        red_i, ox_i = n - 1, 0
    else:
        red_i, ox_i = 0, n - 1
    for i, kind in ((red_i, "red"), (ox_i, "ox")):
        r = prof["regions"][i]; xc = (r["x0"] + r["x1"]) / 2; j = len(prof["x"][i]) // 2
        if kind == "red":
            y = prof["cb"][i][j]
            ax.text(xc, y + 0.55, f"e⁻: {tgt.red_name}" if tgt and tgt.red_name else "e⁻ → reduction",
                    ha="center", fontsize=_f(9.5), color="#0057ff", fontweight="bold", bbox=_WHITE, zorder=8)
        else:
            y = prof["vb"][i][j]
            ax.text(xc, y - 0.6, f"h⁺: {tgt.ox_name}" if tgt and tgt.ox_name else "h⁺ → oxidation",
                    ha="center", fontsize=_f(9.5), color="#ff1744", fontweight="bold", bbox=_WHITE, zorder=8)
    ymin = min(np.min(v) for v in prof["vb"]); ymax = max(np.max(c) for c in prof["cb"])
    ax.set_ylim(ymin - 1.0, ymax + 1.0)
    ax.set_title(f"(c) under light: {scheme}\n" + ("thermodynamically valid" if check.valid else "NOT valid (see below)"),
                 fontsize=_f(10), fontweight="bold", color="#1b5e20" if check.valid else "#d50032")
    if not check.valid:
        ax.text(0.5, -0.17, chr(10).join(r[:95] for r in check.reasons[:3]), transform=ax.transAxes, ha="center",
                va="top", fontsize=_f(8), fontweight="bold", color="#d50032")


def plot_design(materials: Sequence[Material], target=None, scheme: str = "S-scheme",
                fig: Optional[Figure] = None, check=None) -> Figure:
    """Three-panel diagram for 2..N materials listed RP first, OP last.

    ``check`` is the verdict to print on the third panel; by default the bands and redox levels are tested here."""
    mats = list(materials)
    if len(mats) == 2 and mats[0].cb_ev < mats[1].cb_ev:
        mats.reverse()
    tgt = _tgt(target) if target is not None else None
    fig = fig or Figure(figsize=(15, 5.2), dpi=100)
    fig.clear()
    global _SCALE
    _SCALE = float(np.clip(fig.get_figwidth() / 13.0, 0.66, 1.0))            # smaller figure (GUI pane) -> proportionally smaller text
    flt = _NoBoldWarning()
    log = logging.getLogger("matplotlib.font_manager")
    log.addFilter(flt)                                                         # cosmetic 'weight bold not found' note of a fallback glyph font
    try:
        with rc_context({"font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold"}):
            return _plot_design(mats, tgt, scheme, fig, check)
    finally:
        log.removeFilter(flt)


def _plot_design(mats, tgt, scheme, fig, check=None):
    n = len(mats)
    axes = fig.subplots(1, 3, gridspec_kw=dict(width_ratios=[0.35 * n + 0.75, 1.1, 1.1]))
    chk = check or (check_chain(mats, tgt, scheme, require_mechanism=False) if tgt else None)
    if chk is None:
        from .screening import ChainCheck
        chk = ChainCheck(True)
    prof = band_profile(mats)
    _panel_isolated(axes[0], mats, tgt)
    _panel_equilibrium(axes[1], prof, mats)
    _panel_light(axes[2], prof, mats, scheme, tgt, chk)
    mech = " / ".join(i.mechanism for i in prof["interfaces"])
    fig.suptitle(f"{' | '.join(m.formula for m in mats)}  ·  {tgt.name if tgt else 'no target'}  ·  "
                 f"Fermi-level-predicted mechanism: {mech}", fontsize=_f(10), fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ax in axes:                                  # tick labels: bold
        ax.tick_params(labelsize=_f(8.5))
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontweight("bold")
    return fig


def save_design(path: str, materials, target=None, scheme="S-scheme", dpi=200):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(15, 5.2))
    FigureCanvasAgg(fig)
    plot_design(materials, target, scheme, fig)
    fig.savefig(path, dpi=dpi)
    return path
