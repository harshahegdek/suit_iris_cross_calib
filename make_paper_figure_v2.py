#!/usr/bin/env python
"""
Paper figure for the SUIT - IRIS cross-calibration (one row):
    IRIS vs SUIT scatter + BCES bisector fits | SUIT with region masks | IRIS with region masks
    (no titles / panel letters; fit coefficients go in the paper table, see calibration_NB0X.csv)

Input : paper_data_NB0X.npz written by run_cross_calib_v3.py (one per AR / filter)
Output: paper_fig_<AR>_NB0X.pdf (vector, scatter rasterised) and .png (300 dpi), next to the npz

Usage:
  python make_paper_figure.py /path/to/14046_2025-04-03/paper_data_NB03.npz
  python make_paper_figure.py /path/to/FIG_ROOT/*/paper_data_NB0*.npz      # all cases
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter

import numpy as np
import astropy.units as u
from astropy.io import fits
from scipy import ndimage
import sunpy.map

# =============================================================================
# STYLE (edit here)
# =============================================================================
FONT           = 22
FIGSIZE        = (16.0, 6.0)        # inches; one row, double-column
WIDTH_RATIOS   = (1.55, 1.0, 1.0)   # fit : SUIT : IRIS
SUIT_PER_SEC   = True               # SUIT map in DN s^-1 (same unit as the fit x-axis)
SHOW_CLASS_FILL_QS = True           # light fill for quiet Sun on the maps
DPI_PNG        = 300
X_TICK_SPACING = 40                 # arcsec between Solar-X ticks on the maps (avoids overlap at large FONT)
Y_TICK_SPACING = 50                 # arcsec between Solar-Y ticks
IRIS_SCALE     = 1e6                # IRIS shown in units of 10^6 (fit y-axis and colorbar)
SUIT_SCALE     = 1e3                # SUIT map colorbar in units of 10^3
LEGEND_NCOL    = 2                  # fit legend columns

off_set = 2 #offset for legend



plt.rcParams.update({
    "font.size": FONT, "axes.titlesize": FONT, "axes.labelsize": FONT,
    "xtick.labelsize": FONT, "ytick.labelsize": FONT, "legend.fontsize": FONT-off_set,
    "figure.titlesize": FONT, "axes.formatter.use_mathtext": True,
})

NAMES  = {"umbra": "Umbra", "penumbra": "Penumbra", "sunspot": "Sunspot",
          "plage": "Plage", "qs": "Quiet Sun", "all": "Combined"}

# same as run_cross_calib_v3.py: value, face colour, alpha, edge colour
CLASS_STYLE = {
    "qs":       (0, "#20b2aa", 0.15, None),
    "plage":    (1, "#ff33cc", 0.40, "deepskyblue"),
    "penumbra": (2, "#ff8c00", 0.45, "red"),
    "umbra":    (3, "#4b0082", 0.65, "gold"),
}
CLASS_LABEL = {"qs": "Quiet Sun", "plage": "Plage", "penumbra": "Penumbra", "umbra": "Umbra"}

# fit colours = mask face colours, so one class legend serves all three panels
COLORS = {c: CLASS_STYLE[c][1] for c in CLASS_STYLE}
COLORS.update(sunspot="red", all="k")
SCATTER_ORDER = ["qs", "plage", "penumbra", "umbra"]           # drawn bottom -> top
LEGEND_ORDER  = ["qs", "plage", "penumbra", "umbra", "sunspot", "all"]   # same order as class legend

XLABEL = "SUIT NB0{f} [DN s$^{{-1}}$]"
YLABEL = "IRIS [10$^{{{e}}}$ erg s$^{{-1}}$ cm$^{{-2}}$ sr$^{{-1}}$]"


# =============================================================================
# helpers
# =============================================================================
def nonneg(yv):
    yv = np.array(yv, float)
    yv[yv < 0] = np.nan
    return yv


def predict(xv, m, c, cov):
    var = xv**2 * cov[0, 0] + cov[1, 1] + 2 * xv * cov[0, 1]
    return m * xv + c, np.sqrt(np.clip(var, 0, None))


def sci_formatter():
    f = ScalarFormatter(useMathText=True)
    f.set_powerlimits((-3, 4))
    return f


def load(path):
    d = np.load(path, allow_pickle=False)
    regions = [str(r) for r in d["regions"]]
    fits_ = {r: dict(x=d[f"x_{r}"], y=d[f"y_{r}"], m=float(d[f"m_{r}"]), c=float(d[f"c_{r}"]),
                     cov=d[f"cov_{r}"], n=int(d[f"n_{r}"]), r=float(d[f"r_{r}"])) for r in regions}
    header = fits.Header.fromstring(str(d["suit_header"]))
    return dict(ar=str(d["ar"]), tag=str(d["tag"]), filt=int(d["filt"]), date=str(d["date"]),
                t_exp=float(d["t_exp"]), suit=d["suit"].astype(float), iris=d["iris"].astype(float),
                label=d["label"], header=header, fits=fits_)


# =============================================================================
# panels
# =============================================================================
def panel_fit(ax, D):
    F = D["fits"]
    for c in SCATTER_ORDER:
        if c in F:
            ax.scatter(F[c]["x"], F[c]["y"] / IRIS_SCALE, s=3, alpha=0.3, color=COLORS[c],
                       rasterized=True, linewidths=0)
    xmax = max(F[c]["x"].max() for c in F if c != "all") * 1.02
    xf = np.linspace(0, xmax, 300)

    handles, labels = [], []
    for c in LEGEND_ORDER:
        if c not in F:
            continue
        f = F[c]
        if c == "all":
            yf, ef = predict(xf, f["m"], f["c"], f["cov"])
            ln, = ax.plot(xf, nonneg(yf) / IRIS_SCALE, "k-", lw=2.5, zorder=6)
            ax.fill_between(xf, nonneg(yf - ef) / IRIS_SCALE, nonneg(yf + ef) / IRIS_SCALE,
                            color="k", alpha=0.2, zorder=5)
            h = ln
        else:
            ln, = ax.plot(xf, nonneg(f["m"] * xf + f["c"]) / IRIS_SCALE, ls="--", lw=1.8, color=COLORS[c], zorder=4)
            h = ln
        handles.append(h)
        labels.append(NAMES[c])                  # coefficients go in the paper table

    ax.set_xlim(left=-xmax * 0.02, right=xmax)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(XLABEL.format(f=D["filt"]))
    ax.set_ylabel(YLABEL.format(e=int(np.log10(IRIS_SCALE))))
    ax.legend(handles, labels, loc="upper left", ncol=LEGEND_NCOL, handlelength=1.8,
              columnspacing=1.0, handletextpad=0.5, framealpha=0.9, borderpad=0.4,
              labelspacing=0.3)


def overlay_classes(ax, lab, edge_smooth=0.6, lw=1.0):
    rgba = np.zeros(lab.shape + (4,))
    for c, (v, fc, a_, _) in CLASS_STYLE.items():
        if c == "qs" and not SHOW_CLASS_FILL_QS:
            continue
        m = lab == v
        rgba[m, :3] = to_rgb(fc)
        rgba[m, 3] = a_
    ax.imshow(rgba, origin="lower", interpolation="nearest", zorder=2)
    edges = {"plage": lab == 1, "penumbra": lab >= 2, "umbra": lab == 3}
    for c, m in edges.items():
        if m.any():
            sm_ = ndimage.gaussian_filter(m.astype(float), edge_smooth)
            ax.contour(sm_, levels=[0.5], colors=CLASS_STYLE[c][3], linewidths=lw, zorder=3)


def panel_map(fig, ax, data, lab, title, cb_label, show_y=True):
    v = data[np.isfinite(data)]
    im = ax.imshow(data, origin="lower", cmap="gray",
                   vmin=np.percentile(v, 1), vmax=np.percentile(v, 99))
    overlay_classes(ax, np.where(np.isfinite(data), lab, -1))
    lon, lat = ax.coords[0], ax.coords[1]
    lon.set_axislabel("Solar-X")
    lon.set_ticks_position("b")
    lat.set_ticks_position("l")
    lon.set_ticks(spacing=X_TICK_SPACING * u.arcsec)
    lat.set_ticks(spacing=Y_TICK_SPACING * u.arcsec)
    if show_y:
        lat.set_axislabel("Solar-Y")
    else:
        lat.set_ticklabel_visible(False)
        lat.set_axislabel("")
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.02)
    cb.set_label(cb_label)
    cb.formatter = sci_formatter()
    cb.update_ticks()
    return im


def class_legend():
    return [Patch(facecolor=to_rgb(fc) + (min(a_ + 0.2, 1),), edgecolor=ec if ec else "none",
                  label=CLASS_LABEL[c]) for c, (_, fc, a_, ec) in CLASS_STYLE.items()]


# =============================================================================
def make_figure(npz):
    npz = Path(npz)
    D = load(npz)
    smap = sunpy.map.Map(D["suit"], D["header"])
    suit = (D["suit"] / D["t_exp"] if SUIT_PER_SEC else D["suit"]) / SUIT_SCALE
    e_s, e_i = int(np.log10(SUIT_SCALE)), int(np.log10(IRIS_SCALE))
    suit_unit = f"10$^{{{e_s}}}$ " + ("DN s$^{-1}$" if SUIT_PER_SEC else "DN")

    fig = plt.figure(figsize=FIGSIZE)
    gs = fig.add_gridspec(1, 3, width_ratios=WIDTH_RATIOS, wspace=0.18,
                          left=0.06, right=0.97, top=0.92, bottom=0.20)
    ax_fit = fig.add_subplot(gs[0, 0])
    ax_s = fig.add_subplot(gs[0, 1], projection=smap)
    ax_i = fig.add_subplot(gs[0, 2], projection=smap)

    panel_fit(ax_fit, D)
    panel_map(fig, ax_s, suit, D["label"], None, suit_unit)
    panel_map(fig, ax_i, D["iris"] / IRIS_SCALE, D["label"], None,
              f"10$^{{{e_i}}}$ erg s$^{{-1}}$ cm$^{{-2}}$ sr$^{{-1}}$", show_y=False)  # scale in label


    # class legend centred under the whole figure, placed just below the lowest
    # tick / axis label (measured, so it never overlaps whatever FONT is)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    boxes = [inv.transform_bbox(a.get_tightbbox(r)) for a in (ax_fit, ax_s, ax_i)]
    x_mid = 0.5 * (ax_fit.get_position().x0 + ax_i.get_position().x1)
    y_top = min(b.y0 for b in boxes) + 0.02   # small overlap with empty tightbbox padding
    fig.legend(handles=class_legend(), loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(x_mid, y_top), handlelength=1.5, columnspacing=2.0)

    out = npz.parent / f"paper_fig_{D['ar']}_{D['tag']}"
    fig.savefig(out.with_suffix(".pdf"), dpi=DPI_PNG, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=DPI_PNG, bbox_inches="tight")
    plt.close(fig)
    print("saved", out.with_suffix(".pdf"), "and .png")
    print(f"  caption info: AR {D['ar']}, SUIT {D['date'][:19]}, exposure {D['t_exp']} s; "
          f"fit colours follow the region colours of the maps")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", nargs="+", help="paper_data_NB0X.npz file(s)")
    for p in ap.parse_args().npz:
        make_figure(p)