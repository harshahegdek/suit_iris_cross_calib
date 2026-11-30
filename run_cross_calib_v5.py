#!/usr/bin/env python
"""
SUIT - IRIS cross-calibration, v6 (rebuilt from run_cross_calib_v5.py)

Per (AR, filter) case:
  1. files      : SUIT (SUIT_ROOT/<AR>), IRIS raster (same day, closest), and
                  SDO_DIR/<AR>_<date>/{hmi, hmi_los, aia}
  2. IRIS       : SUIT-like map from the effective area (unchanged from v5) + rotation to SUIT time
  3. SUIT error : SUIT_Mg_II_error.pdf, Sec. 4 steps 1-3, on the full 4k image
                  DN -> e- (quadrant gains AMP_G_E..H), shot + read + dark + scatter + PRNU,
                  then / EXPTIME (signal) and / EXPTIME^2 (variance), back to DN -> DN/s
  4. alignment  : sunspot centroid (v5 method), HMI-Ic, AIA 1600, IRIS -> SUIT;
                  HMI LOS gets the HMI-Ic shift
  5. degrading  : resample to the SUIT grid, then Gaussian FWHM = 8 SUIT px (5.6"),
                  normalised convolution (image and validity mask smoothed separately);
                  HMI LOS is only resampled (nearest neighbour), never smoothed
  6. masks      : quiet Sun |B_LOS| < 20 G; umbra I < 0.6 <I_QS>, penumbra 0.6-0.9 <I_QS>
                  (degraded HMI-Ic); plage AIA > <I_QS> + 1 sigma_QS (degraded AIA);
                  no overlap: umbra > penumbra > plage > quiet Sun
  7. fit        : BCES bisector, analytic covariance (Akritas & Bershady 1996), no bootstrap,
                  done twice: SUIT vs degraded IRIS (ivdeg) and SUIT vs resampled IRIS (ivnat)

Saved per case in FIG_ROOT/<AR>_<YYYY-MM-DD>/ :
  maps/          FITS + PNG of all submaps before and after degradation, LOS, SUIT, labels
  LIKE_SUIT_NB{3,4}_weighted_<IRIS date>.fits
  masks_on_suit_and_iris_NB0X.png   (SUIT | IRIS resampled | IRIS degraded)
  iris_vs_suit_by_region_NB0X_{ivdeg,ivnat}.png
  final_fit_<region>_NB0X_{ivdeg,ivnat}.png, final_fit_all_regions_NB0X_{ivdeg,ivnat}.png
  calibration_NB0X_{ivdeg,ivnat}.csv, paper_data_NB0X_{ivdeg,ivnat}.npz
  log_NB0X.txt, result_NB0X.json
Global: FIG_ROOT/calibration_summary.csv (one row per case, with SUIT and IRIS times)

Usage:
  python run_cross_calib_v6.py                          # all ARs, NB03 + NB04
  python run_cross_calib_v6.py --ar 14046 14076         # some ARs, both filters
  python run_cross_calib_v6.py --ar 14046 --filter 4    # one case
  python run_cross_calib_v6.py --redo                   # recompute cases already done
"""
import argparse
import csv
import gc
import glob
import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import numpy as np
import astropy.units as u
from astropy.io import fits as afits
from astropy.coordinates import SkyCoord
from scipy import ndimage

# =============================================================================
# CONFIG
# =============================================================================
BASE      = Path("/harsha/SUIT/SUIT_IRIS_CROSS_CALIB")
SUIT_ROOT = BASE / "data/suit_data/SUIT_DATA_2025"      # <AR>/SUT_*NB03.fits, *NB04.fits
IRIS_DIR  = BASE / "data/iris_data"                     # iris_l2_*.fits
EFF_DIR   = "/harsha/SUIT/nb3/harsha/IRIS_Data"         # NB3_*.txt, NB4_*.txt
SDO_DIR   = BASE / "data/sdo"                           # <AR>_<date>/{hmi, hmi_los, aia}
FIG_ROOT  = BASE / "figures/new_analysis"
SUMMARY   = FIG_ROOT / "calibration_summary.csv"
FILTERS   = (3, 4)

# ---- SUIT error (SUIT_Mg_II_error.pdf, Sec. 2.1 / 4) ----
QUADRANT_OF_CHANNEL = {"E": "bl", "F": "br", "G": "tr", "H": "tl"}   # bl = bottom-left, ...
READ_NOISE_E  = np.sqrt(9.0)                  # sigma_R = sqrt(READ_SIG), READ_SIG = 9
DARK_RATE     = 1.82                          # D = 1.82 * EXPTIME + READ_TIME (as in the PDF)
READ_TIME     = 18.0
SCATTER_BOXES = [(3300, 3100), (850, 3100), (850, 990), (3300, 990)]  # (x, y) centres, 4k px
SCATTER_HALF  = 100                           # boxes are 200 x 200
SCATTER_PCT   = {3: None, 4: None}            # None -> off-disk box method (PDF Eq. 4)
PRNU_PCT      = {3: 0.0, 4: 0.0}              # 0 until the values are known

# ---- degradation ----
PSF_FWHM_PX  = 8.0                            # SUIT PSF, Gaussian FWHM in SUIT pixels (5.6")
RESAMPLE_ALG = "exact"                        # resampling of HMI-Ic, AIA, IRIS onto the SUIT grid
CUTOUT_PAD   = 100 * u.arcsec                 # native cutout margin around the IRIS FOV

# ---- masks ----
BLOS_QS      = 20.0                           # G
UMBRA_MAX    = 0.6                            # x <I_QS> (HMI-Ic)
PENUMBRA_MAX = 0.9
K_PLAGE      = 1.0                            # AIA > <I_QS> + K * sigma_QS

# ---- fit ----
MIN_N        = 20
N_MC_IRIS    = 100                            # Monte Carlo draws for IRIS error on resampling

SUIT_RE = re.compile(r"_(\d{4}-\d{2}-\d{2})T(\d{2})\.(\d{2})\.(\d{2})\.\d+_[^_]*NB0(\d)\.fits$")
IRIS_RE = re.compile(r"^iris_l2_(\d{8})_(\d{6})_\d+_raster.*\.fits$")

CLASS_CODE = {"qs": 0, "plage": 1, "penumbra": 2, "umbra": 3}      # -1 = invalid / no class
FIT_VERSIONS = {"ivdeg": "IRIS degraded (8 px Gaussian)",
                "ivnat": "IRIS resampled only"}


# =============================================================================
# 1. file discovery
# =============================================================================
def suit_files_for(ar):
    """{filter: (path, datetime from file name)} for one AR folder."""
    out = {}
    for f in sorted((SUIT_ROOT / ar).glob("SUT*.fits")):
        m = SUIT_RE.search(f.name)
        if not m:
            continue
        t = datetime.strptime(f"{m[1]} {m[2]}:{m[3]}:{m[4]}", "%Y-%m-%d %H:%M:%S")
        filt = int(m[5])
        if filt in out:
            print(f"  WARNING {ar}: more than one NB0{filt} file, using {out[filt][0].name}")
            continue
        out[filt] = (f, t)
    return out


def match_iris(t_suit):
    """IRIS raster on the same day as SUIT, closest in time. (path, time, |dt| s) or None."""
    best = None
    for f in sorted(IRIS_DIR.glob("iris_l2_*.fits")):
        m = IRIS_RE.match(f.name)
        if not m:
            continue
        t = datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S")
        if t.date() != t_suit.date():
            continue
        d = abs((t - t_suit).total_seconds())
        if best is None or d < best[2]:
            best = (f, t, d)
    return best


def case_dir_for(ar, t_suit):
    return FIG_ROOT / f"{ar}_{t_suit:%Y-%m-%d}"


def sdo_dir_for(ar, t_suit):
    return SDO_DIR / f"{ar}_{t_suit:%Y-%m-%d}"


def find_sdo(sdo_dir):
    """(hmi_ic, hmi_los, aia) paths, or None if any folder is empty."""
    out = []
    for sub in ("hmi", "hmi_los", "aia"):
        files = sorted((sdo_dir / sub).glob("*.fits"))
        if not files:
            return None
        if len(files) > 1:
            print(f"  WARNING: {len(files)} files in {sdo_dir / sub}, using {files[0].name}")
        out.append(files[0])
    return tuple(out)


# =============================================================================
# 2. IRIS SUIT-like map (unchanged from v5)
# =============================================================================
def load_eff_area(filt):
    files = sorted(glob.glob(os.path.join(EFF_DIR, "*.txt")))
    sel = [f for f in files if os.path.basename(f).split("_")[0] == f"NB{filt}"]
    assert len(sel) == 1, f"expected one effective-area file for NB{filt}, found {sel}"
    eff_file = sel[0]
    print("effective area:", eff_file)

    wav, eff_area = np.loadtxt(eff_file, unpack=True)
    wav = wav * 10              # to A
    eff_area = eff_area * 1e4   # to cm^2
    half_max = 0.5 * np.max(eff_area)
    crossings = np.where(np.diff(np.sign(eff_area - half_max)) != 0)[0]
    cross_wav = np.array([wav[i] + (half_max - eff_area[i]) * (wav[i + 1] - wav[i])
                          / (eff_area[i + 1] - eff_area[i]) for i in crossings])
    assert len(cross_wav) >= 2, "effective area: fewer than two half-max crossings"
    wav1, wav2 = cross_wav[0], cross_wav[-1]
    print(f"FWHM = {wav2 - wav1:.3f} A, centre = {(wav1 + wav2) / 2:.3f} A")
    return eff_file, wav, eff_area, wav1, wav2


def interpolate_eff_area(sa, wav, eff_area):
    idx = np.argsort(wav)
    wav = np.asarray(wav)[idx]
    eff_area = np.asarray(eff_area)[idx]
    return sa, np.interp(sa, wav, eff_area, left=np.nan, right=np.nan)


def build_iris_like(iris_file, eff_file, wav, eff_area, wav1, wav2, out_dir):
    from irispy.io import read_files
    from irispy.utils.spectrograph import radiometric_calibration
    from sunpy.map import make_fitswcs_header

    raster = read_files(str(iris_file), uncertainty=True)
    calibrated = radiometric_calibration(raster["Mg II k 2796"])
    cube_obj = calibrated[0]
    del raster

    cube = np.asarray(cube_obj.data, float)
    sig  = np.asarray(cube_obj.uncertainty.array, float)
    sa   = cube_obj.spectral_axis.to(u.AA).value
    w3   = cube_obj.wcs

    _, eff_1 = interpolate_eff_area(sa, wav, eff_area)
    if np.isnan(eff_1).any():
        print(f"  WARNING: effective-area curve does not cover {np.isnan(eff_1).sum()} IRIS "
              f"wavelength bins -> weight 0 there")
        eff_1 = np.nan_to_num(eff_1, nan=0.0)
    weights = eff_1 / np.nanmax(eff_1)

    dl = np.diff(sa)
    c = np.zeros_like(sa)
    c[:-1] += dl / 2
    c[1:]  += dl / 2
    cw = c * weights
    ok = np.isfinite(cube) & np.isfinite(sig)
    band     = np.sum(np.where(ok, cube * cw, 0.0), axis=2)
    band_err = np.sqrt(np.sum(np.where(ok, (sig * cw) ** 2, 0.0), axis=2))
    cover = np.sum(np.where(ok, cw, 0.0), axis=2) / np.sum(cw)
    band[cover < 0.98] = np.nan
    band_err[cover < 0.98] = np.nan
    n_raster, n_slit, _ = cube.shape
    del cube, sig, ok
    gc.collect()
    print("median rel. error:", np.nanmedian(band_err / band))
    print(f"NaN fraction     : {np.isnan(band).mean():.2%}")
    assert np.isfinite(band).any(), "IRIS band map is all NaN"

    BAND = f"SUIT_{os.path.basename(eff_file).split('_')[0]}_weighted"
    WV1, WV2 = wav1, wav2
    WCEN, WFWHM = (wav1 + wav2) / 2, wav2 - wav1

    def sky_at(r, s):
        r = np.atleast_1d(np.asarray(r, float))
        s = np.atleast_1d(np.asarray(s, float))
        return w3.pixel_to_world(np.zeros_like(r), s, r)[1]

    cx, cy = n_raster / 2.0, n_slit / 2.0
    d = 1.0
    c0 = sky_at(cx, cy)
    cr = sky_at(cx + d, cy)
    cs = sky_at(cx, cy + d)
    cosT = np.cos(c0.Ty.to_value(u.rad))[0]

    def dxy(a_, b_):
        return (np.array([(a_.Tx - b_.Tx).to_value(u.arcsec)[0] * cosT,
                          (a_.Ty - b_.Ty).to_value(u.arcsec)[0]]) / d)

    J = np.column_stack([dxy(cr, c0), dxy(cs, c0)])
    scale_x = np.linalg.norm(J[:, 0])
    scale_y = np.linalg.norm(J[:, 1])
    pc = J / np.array([scale_x, scale_y])
    print(f"scale x {scale_x:.4f}\"/pix  y {scale_y:.4f}\"/pix  "
          f"rot {np.degrees(np.arctan2(pc[1, 0], pc[0, 0])):+.4f} deg")
    assert 0.01 < scale_x < 100 and 0.01 < scale_y < 100, "scale out of range - WCS broken"
    assert abs(abs(np.linalg.det(pc)) - 1) < 0.02, "pc not a rotation"

    data2d = band.T.astype(np.float32)
    err2d  = band_err.T.astype(np.float32)
    ref_coord = SkyCoord(c0.Tx[0], c0.Ty[0], frame="helioprojective",
                         obstime=c0.obstime, observer=c0.observer, rsun=c0.rsun)
    hdr = make_fitswcs_header(
        data2d, ref_coord,
        reference_pixel=[cx, cy] * u.pix,
        scale=[scale_x, scale_y] * u.arcsec / u.pix,
        rotation_matrix=pc,
        instrument="IRIS", telescope="IRIS", detector="NUV",
        observatory="IRIS", wavelength=WCEN * u.AA,
        unit=u.erg / (u.s * u.cm**2 * u.sr),
    )
    hdr["BUNIT"]    = "erg/(s cm2 sr)"
    hdr["BANDNAME"] = (BAND, "Synthesized SUIT band")
    hdr["BANDMETH"] = ("SUIT_effarea", "I_lam * A_eff/max(A_eff), trapezoid")
    hdr["WAVEMIN"]  = (round(WV1, 4), "Filter half-max lower edge [Angstrom]")
    hdr["WAVEMAX"]  = (round(WV2, 4), "Filter half-max upper edge [Angstrom]")
    hdr["WAVEFWHM"] = (round(WFWHM, 4), "Band FWHM [Angstrom]")
    hdr["DATEREF"]  = (str(c0.obstime.isot), "Single time - raster is time-slanted")
    hdr["COMMENT"]  = "Raster columns have differing times; DATE-OBS is nominal only."

    header = afits.Header()
    for key, value in hdr.items():
        try:
            header[key] = value
        except (ValueError, TypeError):
            print(f"Skipping: {key} = {value!r}")
    err_header = header.copy()
    err_header["EXTNAME"] = "ERROR"
    err_header["BTYPE"]   = "uncertainty"
    err_header["ERRTYPE"] = ("photon+read noise, 1 sigma", "Random error only")

    out = Path(out_dir) / f"LIKE_{BAND}_{cube_obj.meta.date_start.value}.fits"
    afits.HDUList([afits.PrimaryHDU(data=data2d, header=header),
                   afits.ImageHDU(data=err2d, header=err_header, name="ERROR")]
                  ).writeto(out, overwrite=True)
    print("saved", out)
    return out


def load_iris_like(like_path, filt):
    import sunpy.map
    with afits.open(like_path) as hd:
        iris_map = sunpy.map.Map(np.array(hd[0].data), hd[0].header)
        iris_err = np.array(hd["ERROR"].data)
    assert f"NB{filt}" in str(iris_map.meta.get("bandname", "")), \
        "weighted IRIS file is not for the selected filter"
    return iris_map, iris_err


def rotate_iris_to_suit(iris_map, suit_map):
    """Shift the IRIS map for solar rotation between IRIS and SUIT times (v5 method)."""
    from sunpy.time import parse_time
    from sunpy.coordinates import propagate_with_solar_surface

    dt_h = (parse_time(suit_map.date) - parse_time(iris_map.date)).to_value("hour")
    ny, nx = iris_map.data.shape
    cen = iris_map.wcs.pixel_to_world((nx - 1) / 2, (ny - 1) / 2)
    cen_fixed = cen.transform_to(suit_map.coordinate_frame)
    with propagate_with_solar_surface():
        cen_rot = cen.transform_to(suit_map.coordinate_frame)
    dTx = (cen_rot.Tx - cen_fixed.Tx).to(u.arcsec)
    dTy = (cen_rot.Ty - cen_fixed.Ty).to(u.arcsec)
    if not (np.isfinite(dTx) and np.isfinite(dTy)):
        print("  WARNING: IRIS FOV centre off-disk, no rotation correction")
        dTx, dTy = 0 * u.arcsec, 0 * u.arcsec
    print(f"IRIS - SUIT dt = {dt_h:+.2f} h  -> rotation shift dTx {dTx:+.2f}, dTy {dTy:+.2f}")
    return iris_map.shift_reference_coord(dTx, dTy), dt_h, dTx, dTy


# =============================================================================
# 3. SUIT error (SUIT_Mg_II_error.pdf, Sec. 4 steps 1-3)
# =============================================================================
def suit_gain_map(suit_map):
    """Per-pixel gain [e-/DN] from AMP_G_E..H, placed by QUADRANT_OF_CHANNEL."""
    ny, nx = suit_map.data.shape
    hy, hx = ny // 2, nx // 2
    quad = {"bl": (slice(0, hy), slice(0, hx)), "br": (slice(0, hy), slice(hx, nx)),
            "tr": (slice(hy, ny), slice(hx, nx)), "tl": (slice(hy, ny), slice(0, hx))}
    gains = {ch: float(str(suit_map.meta[f"amp_g_{ch.lower()}"]).strip()) for ch in "EFGH"}
    g = np.empty((ny, nx), float)
    for ch, q in QUADRANT_OF_CHANNEL.items():
        g[quad[q]] = gains[ch]
    return g, gains


def suit_error(suit_map, filt):
    """Full-image SUIT rate [DN/s] and 1-sigma error [DN/s] maps."""
    import sunpy.map
    dn = np.asarray(suit_map.data, float)
    t = float(suit_map.meta["exptime"])
    g, gains = suit_gain_map(suit_map)

    pe = dn * g                                                   # step 1: DN -> e-
    with np.errstate(invalid="ignore"):
        v_shot = np.where(pe >= 0, pe, np.nan)                    # negatives masked
    v_read = READ_NOISE_E ** 2
    v_dark = DARK_RATE * t + READ_TIME                            # sigma_D = sqrt(D)
    if SCATTER_PCT[filt] is None:
        H = SCATTER_HALF
        sd = [np.nanstd(pe[y - H:y + H, x - H:x + H], ddof=1) for x, y in SCATTER_BOXES]
        v_sc = np.max(sd) ** 2                                    # PDF Eq. 4
        sc_txt = f"box method, box std (e-) = {np.round(sd, 2)} -> sigma_sc = {np.max(sd):.2f} e-"
    else:
        v_sc = (pe * SCATTER_PCT[filt] / 100) ** 2
        sc_txt = f"{SCATTER_PCT[filt]} % of signal"
    v_prnu = (pe * PRNU_PCT[filt] / 100) ** 2
    if PRNU_PCT[filt] == 0:
        print("  WARNING: PRNU_PCT = 0 -> PRNU residual not included")
    var_pe = v_shot + v_read + v_dark + v_sc + v_prnu             # step 2

    rate = dn / t                                                 # step 3: / t, / t^2
    err = np.sqrt(var_pe) / g / t                                 # back to DN
    print(f"SUIT gains {gains}, EXPTIME = {t} s")
    print(f"  read sigma = {READ_NOISE_E:.2f} e-, dark D = {v_dark:.2f} e-, scatter: {sc_txt}")
    info = dict(exptime=t, gains=gains, dark_e=v_dark, scatter_var_e=float(np.nanmean(v_sc)))
    return (sunpy.map.Map(rate, suit_map.meta), sunpy.map.Map(err, suit_map.meta), info)


# =============================================================================
# SUIT patch (IRIS FOV) on exact SUIT pixels
# =============================================================================
def pixel_cut(m, y0, y1, x0, x1):
    """Pixel slice of a map, WCS kept consistent by shifting CRPIX."""
    import sunpy.map
    meta = m.meta.copy()
    meta["crpix1"] = meta["crpix1"] - x0
    meta["crpix2"] = meta["crpix2"] - y0
    return sunpy.map.Map(np.array(m.data[y0:y1, x0:x1]), meta)


def iris_fov_box(iris_map, frame):
    """bl, tr SkyCoords of the IRIS FOV, in the SUIT frame (v5 method)."""
    ny, nx = iris_map.data.shape
    c = iris_map.wcs.pixel_to_world([0, nx - 1, 0, nx - 1], [0, 0, ny - 1, ny - 1])
    bl = SkyCoord(c.Tx.min(), c.Ty.min(), frame=frame)
    tr = SkyCoord(c.Tx.max(), c.Ty.max(), frame=frame)
    print("IRIS Tx:", c.Tx.min(), "to", c.Tx.max(), "  Ty:", c.Ty.min(), "to", c.Ty.max())
    return bl, tr


def suit_grid(rate_full, err_full, bl, tr):
    """SUIT patch on the IRIS FOV + a larger patch (margin 3 FWHM) for convolution."""
    ny, nx = rate_full.data.shape
    corners = SkyCoord([bl.Tx, tr.Tx, bl.Tx, tr.Tx], [bl.Ty, bl.Ty, tr.Ty, tr.Ty],
                       frame=rate_full.coordinate_frame)
    px, py = rate_full.wcs.world_to_pixel(corners)
    x0, x1 = max(int(np.floor(px.min())), 0), min(int(np.ceil(px.max())) + 1, nx)
    y0, y1 = max(int(np.floor(py.min())), 0), min(int(np.ceil(py.max())) + 1, ny)
    M = int(np.ceil(3 * PSF_FWHM_PX))
    X0, X1, Y0, Y1 = max(x0 - M, 0), min(x1 + M, nx), max(y0 - M, 0), min(y1 + M, ny)

    sig = PSF_FWHM_PX / (2 * np.sqrt(2 * np.log(2)))
    h = int(np.ceil(4 * sig))
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    K = np.exp(-(xx**2 + yy**2) / (2 * sig**2))
    K /= K.sum()

    ref = pixel_cut(rate_full, y0, y1, x0, x1)
    grid = SimpleNamespace(
        ref=ref, err=pixel_cut(err_full, y0, y1, x0, x1),
        big=pixel_cut(rate_full, Y0, Y1, X0, X1),
        ys=slice(y0 - Y0, y1 - Y0), xs=slice(x0 - X0, x1 - X0),
        kernel=K, bl=bl, tr=tr,
        sc_x=ref.scale.axis1.to_value(u.arcsec / u.pix),
        sc_y=ref.scale.axis2.to_value(u.arcsec / u.pix))
    print(f"SUIT patch {ref.data.shape}, convolution patch {grid.big.data.shape}, "
          f"{grid.sc_x:.3f} x {grid.sc_y:.3f} arcsec/px, PSF FWHM {PSF_FWHM_PX} px "
          f"= {PSF_FWHM_PX * grid.sc_x:.2f}\"")
    return grid


def cutout(mp, grid, margin):
    b = SkyCoord(grid.bl.Tx - margin, grid.bl.Ty - margin, frame=grid.bl.frame)
    t = SkyCoord(grid.tr.Tx + margin, grid.tr.Ty + margin, frame=grid.tr.frame)
    return mp.submap(b, top_right=t)


# =============================================================================
# 5. degradation : resample to SUIT grid, then normalised Gaussian convolution
# =============================================================================
def norm_conv(arr, K, var=None):
    """Normalised convolution: image and validity mask smoothed separately.
    With var, the variance is propagated with K^2."""
    valid = np.isfinite(arr) if var is None else (np.isfinite(arr) & np.isfinite(var))
    den = ndimage.convolve(valid.astype(float), K, mode="constant", cval=0.0)
    num = ndimage.convolve(np.where(valid, arr, 0.0), K, mode="constant", cval=0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
        out_var = None
        if var is not None:
            out_var = ndimage.convolve(np.where(valid, var, 0.0), K**2,
                                       mode="constant", cval=0.0) / den**2
    out[den < 0.5] = np.nan
    if out_var is not None:
        out_var[den < 0.5] = np.nan
    return out, out_var


def resample_big(mp, grid):
    return mp.reproject_to(grid.big.wcs, algorithm=RESAMPLE_ALG).data.astype(float)


def degrade_to_grid(mp, grid):
    """(degraded, resampled-only) arrays on the SUIT patch grid."""
    big = resample_big(mp, grid)
    deg, _ = norm_conv(big, grid.kernel)
    return deg[grid.ys, grid.xs], big[grid.ys, grid.xs]


def resample_with_error(mp, err, grid, n=N_MC_IRIS, seed=0):
    """Resample map and its 1-sigma error to the convolution patch (Monte Carlo, v5)."""
    import sunpy.map
    rng = np.random.default_rng(seed)
    out = resample_big(mp, grid)
    err = np.asarray(err, float)
    acc = np.zeros(out.shape)
    for _ in range(n):
        noise = np.nan_to_num(rng.standard_normal(err.shape) * err)
        acc += resample_big(sunpy.map.Map(noise, mp.meta), grid) ** 2
    out_err = np.sqrt(acc / n)
    out_err[~np.isfinite(out)] = np.nan
    return out, out_err


# =============================================================================
# 4. alignment : sunspot centroid (v5 method)
# =============================================================================
def spot_px(d, near=None, box=40, smooth=3, frac=0.35, despike=5):
    f = np.nan_to_num(d, nan=np.nanmedian(d)).astype(float)
    f = ndimage.median_filter(f, size=despike)
    f = ndimage.gaussian_filter(f, smooth)
    if near is None:
        y0, x0 = np.unravel_index(np.argmin(f), f.shape)
    else:
        ny_, nx_ = int(near[0]), int(near[1])
        ys0 = slice(max(0, ny_ - box), ny_ + box)
        xs0 = slice(max(0, nx_ - box), nx_ + box)
        loc = np.unravel_index(np.argmin(f[ys0, xs0]), f[ys0, xs0].shape)
        y0, x0 = loc[0] + ys0.start, loc[1] + xs0.start
    ys = slice(max(0, y0 - box), y0 + box)
    xs = slice(max(0, x0 - box), x0 + box)
    sub_ = f[ys, xs]
    thr = sub_.min() + frac * (np.median(sub_) - sub_.min())
    cy, cx = ndimage.center_of_mass(np.where(sub_ < thr, thr - sub_, 0.0))
    return cy + ys.start, cx + xs.start


def align_to_suit(mp, name, grid, sx, sy, box=30, n_iter=5, tol=0.3):
    """Shift mp until the centroid of its degraded spot matches the SUIT spot."""
    def err(m):
        iy, ix = spot_px(degrade_to_grid(m, grid)[0], near=(sy, sx), box=box)
        return sx - ix, sy - iy

    meas, shift = mp, np.zeros(2)
    ex, ey = err(meas)
    print(f"\n{name}: centroid alignment")
    for it in range(n_iter):
        print(f"  iter {it}: error dx {ex:+.2f}, dy {ey:+.2f} px")
        if np.hypot(ex, ey) < tol:
            break
        step = np.array([ex * grid.sc_x, ey * grid.sc_y])
        improved = False
        for sign in (+1, -1):
            trial = meas.shift_reference_coord(sign * step[0] * u.arcsec, sign * step[1] * u.arcsec)
            tex, tey = err(trial)
            if np.hypot(tex, tey) < np.hypot(ex, ey):
                meas, shift, (ex, ey) = trial, shift + sign * step, (tex, tey)
                improved = True
                break
        if not improved:
            print("  no further improvement - stopping")
            break
    r_ = np.hypot(ex, ey)
    print(f"  residual {r_:.2f} px ({r_ * grid.sc_x:.2f}\"), "
          f"total shift = ({shift[0]:+.2f}\", {shift[1]:+.2f}\")")
    assert r_ < 2, f"{name} alignment did not converge"
    return meas, shift


# =============================================================================
# 6. masks
# =============================================================================
def qs_stats(img, qs):
    v = img[qs & np.isfinite(img)]
    return v.mean(), v.std(ddof=1), v.size


def make_masks(hmi_deg, aia_deg, blos, suit):
    """Label map on the SUIT grid: -1 none, 0 qs, 1 plage, 2 penumbra, 3 umbra."""
    valid = np.isfinite(hmi_deg) & np.isfinite(aia_deg) & np.isfinite(blos) & np.isfinite(suit)
    qs_field = valid & (np.abs(blos) < BLOS_QS)
    assert qs_field.sum() > 10, f"too few |B_LOS| < {BLOS_QS} G pixels"

    Ic_QS, _, n_ic = qs_stats(hmi_deg, qs_field)
    I_QS, sig_QS, n_aia = qs_stats(aia_deg, qs_field)
    with np.errstate(invalid="ignore"):
        r = hmi_deg / Ic_QS
        umbra    = valid & (r < UMBRA_MAX)
        penumbra = valid & (r >= UMBRA_MAX) & (r < PENUMBRA_MAX)
        plage    = valid & (aia_deg > I_QS + K_PLAGE * sig_QS) & ~umbra & ~penumbra
    qs = qs_field & ~umbra & ~penumbra & ~plage

    label = np.full(suit.shape, -1, np.int8)
    label[qs] = CLASS_CODE["qs"]
    label[plage] = CLASS_CODE["plage"]
    label[penumbra] = CLASS_CODE["penumbra"]
    label[umbra] = CLASS_CODE["umbra"]

    stats = dict(Ic_QS=float(Ic_QS), n_qs_field=int(n_ic), aia_I_QS=float(I_QS),
                 aia_sig_QS=float(sig_QS), plage_thr=float(I_QS + K_PLAGE * sig_QS))
    print(f"\nQuiet-Sun field |B_LOS| < {BLOS_QS} G: {n_ic} px")
    print(f"HMI-Ic deg : <I_QS> = {Ic_QS:.3f}; umbra < {UMBRA_MAX}, penumbra < {PENUMBRA_MAX}")
    print(f"AIA deg    : <I_QS> = {I_QS:.3f}, sigma_QS = {sig_QS:.3f}, plage > "
          f"{stats['plage_thr']:.3f} = {stats['plage_thr'] / I_QS:.3f} <I_QS>")
    for c, k in CLASS_CODE.items():
        print(f"  {c:9s}: {(label == k).sum():6d} px")
    print(f"  no class : {(valid & (label < 0)).sum():6d} px")
    if not umbra.any():
        print("WARNING: no umbra after degradation")
    return label, stats


# =============================================================================
# saving maps (FITS + PNG)
# =============================================================================
def save_native_fits(path, mp, err=None):
    hdus = [afits.PrimaryHDU(np.asarray(mp.data, np.float32), mp.fits_header)]
    if err is not None:
        hdus.append(afits.ImageHDU(np.asarray(err, np.float32), mp.fits_header, name="ERROR"))
    afits.HDUList(hdus).writeto(path, overwrite=True)


def save_grid_fits(path, data, grid, src, bunit, history, err=None):
    """Data on the SUIT grid: SUIT WCS, source instrument and time."""
    hdr = grid.ref.wcs.to_header()
    hdr["INSTRUME"] = (str(src.instrument), "source instrument")
    hdr["SRC-DATE"] = (src.date.isot, "observation time of the source data")
    hdr["GRIDDATE"] = (grid.ref.date.isot, "time of the SUIT grid")
    hdr["BUNIT"] = bunit
    hdr["HISTORY"] = history
    hdus = [afits.PrimaryHDU(np.asarray(data, np.float32), hdr)]
    if err is not None:
        hdus.append(afits.ImageHDU(np.asarray(err, np.float32), hdr, name="ERROR"))
    afits.HDUList(hdus).writeto(path, overwrite=True)


def plot_map_png(path, data, wcs, title, unit="", cmap="gray", symmetric=False,
                 contours=(), contour_wcs=None):
    """Map image; contours = [(mask on contour_wcs grid, colour, label), ...]."""
    data = np.asarray(data, float)
    v = data[np.isfinite(data)]
    if v.size == 0:
        return
    if symmetric:
        vl = np.percentile(np.abs(v), 99)
        vmin, vmax = -vl, vl
    else:
        vmin, vmax = np.percentile(v, 1), np.percentile(v, 99)
    fig = plt.figure(figsize=(7.5, 6.5))
    ax = fig.add_subplot(projection=wcs)
    im = ax.imshow(data, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    handles = []
    for mask, color, lab in contours:
        if mask.any():
            kw = {} if contour_wcs is None else dict(transform=ax.get_transform(contour_wcs))
            ax.contour(mask.astype(float), levels=[0.5], colors=color, linewidths=1.0, **kw)
            handles.append(Line2D([], [], color=color, label=lab))
    if handles:
        ax.legend(handles=handles, loc="upper right", fontsize=9, framealpha=0.8)
    ax.set_title(title, fontsize=11)
    ax.coords[0].set_axislabel("Solar-X")
    ax.coords[1].set_axislabel("Solar-Y")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=unit)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_all_maps(mdir, TAG, grid, nat, deg, los_grid, label, iris_err):
    """FITS + PNG of every map before and after degradation."""
    mdir.mkdir(parents=True, exist_ok=True)
    ref_wcs = grid.ref.wcs
    m = {c: label == k for c, k in CLASS_CODE.items()}
    spot_c = [(m["umbra"], "gold", "umbra"), (m["penumbra"] | m["umbra"], "red", "penumbra")]
    aia_c = [(m["plage"], "deepskyblue", "plage"), (m["qs"], "lime", "quiet Sun")]
    unit = {"hmi_ic": str(nat["hmi_ic"].meta.get("bunit", "")),
            "aia1600": str(nat["aia1600"].meta.get("bunit", "DN")),
            "hmi_los": "G", "iris": "erg s$^{-1}$ cm$^{-2}$ sr$^{-1}$"}

    # ---- native submaps (aligned, IRIS FOV) ----
    for k, mp in nat.items():
        save_native_fits(mdir / f"{k}_sub_{TAG}.fits", mp,
                         err=iris_err["sub"] if k == "iris" else None)
    plot_map_png(mdir / f"aia1600_sub_{TAG}.png", nat["aia1600"].data, nat["aia1600"].wcs,
                 f"AIA 1600 native submap  {nat['aia1600'].date.isot[:19]}", unit["aia1600"])
    plot_map_png(mdir / f"aia1600_sub_masks_{TAG}.png", nat["aia1600"].data, nat["aia1600"].wcs,
                 "AIA 1600 native + plage / quiet-Sun", unit["aia1600"],
                 contours=aia_c, contour_wcs=ref_wcs)
    plot_map_png(mdir / f"hmi_ic_sub_{TAG}.png", nat["hmi_ic"].data, nat["hmi_ic"].wcs,
                 f"HMI continuum native + umbra / penumbra  {nat['hmi_ic'].date.isot[:19]}",
                 unit["hmi_ic"], contours=spot_c, contour_wcs=ref_wcs)
    plot_map_png(mdir / f"hmi_los_sub_{TAG}.png", nat["hmi_los"].data, nat["hmi_los"].wcs,
                 f"HMI B_LOS native  {nat['hmi_los'].date.isot[:19]}", "G", symmetric=True)
    plot_map_png(mdir / f"iris_sub_{TAG}.png", nat["iris"].data, nat["iris"].wcs,
                 f"IRIS SUIT-weighted native  {nat['iris'].date.isot[:19]}", unit["iris"])

    # ---- on the SUIT grid (degraded; LOS resampled only) ----
    hist = f"resampled ({RESAMPLE_ALG}) + Gaussian FWHM {PSF_FWHM_PX} SUIT px"
    save_grid_fits(mdir / f"hmi_ic_deg_{TAG}.fits", deg["hmi_ic"], grid, nat["hmi_ic"],
                   unit["hmi_ic"], hist)
    save_grid_fits(mdir / f"aia1600_deg_{TAG}.fits", deg["aia1600"], grid, nat["aia1600"],
                   unit["aia1600"], hist)
    save_grid_fits(mdir / f"iris_deg_{TAG}.fits", deg["iris"], grid, nat["iris"],
                   "erg/(s cm2 sr)", hist, err=iris_err["deg"])
    save_grid_fits(mdir / f"iris_res_{TAG}.fits", deg["iris_res"], grid, nat["iris"],
                   "erg/(s cm2 sr)", f"resampled ({RESAMPLE_ALG}) only", err=iris_err["res"])
    save_grid_fits(mdir / f"hmi_los_on_suit_{TAG}.fits", los_grid, grid, nat["hmi_los"],
                   "G", "resampled nearest neighbour, NOT smoothed")
    save_native_fits(mdir / f"suit_sub_{TAG}.fits", grid.ref, err=grid.err.data)
    lab_hdr = grid.ref.wcs.to_header()
    lab_hdr["COMMENT"] = "label: -1 none, 0 quiet Sun, 1 plage, 2 penumbra, 3 umbra"
    afits.PrimaryHDU(label, lab_hdr).writeto(mdir / f"labels_{TAG}.fits", overwrite=True)

    plot_map_png(mdir / f"aia1600_deg_{TAG}.png", deg["aia1600"], ref_wcs,
                 "AIA 1600 degraded (SUIT grid)", unit["aia1600"])
    plot_map_png(mdir / f"aia1600_deg_masks_{TAG}.png", deg["aia1600"], ref_wcs,
                 "AIA 1600 degraded + plage / quiet-Sun", unit["aia1600"],
                 contours=aia_c, contour_wcs=ref_wcs)
    plot_map_png(mdir / f"hmi_ic_deg_{TAG}.png", deg["hmi_ic"], ref_wcs,
                 "HMI continuum degraded + umbra / penumbra", unit["hmi_ic"],
                 contours=spot_c, contour_wcs=ref_wcs)
    plot_map_png(mdir / f"hmi_los_on_suit_{TAG}.png", los_grid, ref_wcs,
                 "HMI B_LOS on SUIT grid (not smoothed)", "G", symmetric=True)
    plot_map_png(mdir / f"iris_deg_{TAG}.png", deg["iris"], ref_wcs,
                 "IRIS SUIT-weighted degraded (SUIT grid)", unit["iris"])
    plot_map_png(mdir / f"suit_sub_{TAG}.png", grid.ref.data, ref_wcs,
                 f"SUIT {TAG}  {grid.ref.date.isot[:19]}", "DN s$^{-1}$")
    print("saved maps in", mdir)


# =============================================================================
# masks on SUIT and IRIS (v5 figure)
# =============================================================================
CLASS_STYLE = {
    "qs":       (0, "#20b2aa", 0.15, None),
    "plage":    (1, "#ff33cc", 0.40, "deepskyblue"),
    "penumbra": (2, "#ff8c00", 0.45, "red"),
    "umbra":    (3, "#4b0082", 0.65, "gold"),
}


def overlay_classes(ax, lab, edge_smooth=0.6, lw=1.0):
    rgba = np.zeros(lab.shape + (4,))
    for c, (v, fc, a_, _) in CLASS_STYLE.items():
        msk = lab == v
        rgba[msk, :3] = to_rgb(fc)
        rgba[msk, 3] = a_
    ax.imshow(rgba, origin="lower", interpolation="nearest", zorder=2)
    edges = {"plage": lab == 1, "penumbra": lab >= 2, "umbra": lab == 3}
    for c, msk in edges.items():
        if msk.any():
            sm_ = ndimage.gaussian_filter(msk.astype(float), edge_smooth)
            ax.contour(sm_, levels=[0.5], colors=CLASS_STYLE[c][3], linewidths=lw, zorder=3)


def plot_masks_on_suit_iris(path, grid, panels, label, title):
    """panels = [(data on SUIT grid, title, unit), ...]; same label map drawn on each."""
    n = len(panels)
    fig = plt.figure(figsize=(8 * n, 9))
    for i, (data, ttl, unit) in enumerate(panels):
        ax = fig.add_subplot(1, n, i + 1, projection=grid.ref.wcs)
        data = np.asarray(data, float)
        v = data[np.isfinite(data)]
        im = ax.imshow(data, origin="lower", cmap="gray",
                       vmin=np.percentile(v, 1), vmax=np.percentile(v, 99))
        overlay_classes(ax, np.where(np.isfinite(data), label, -1))
        ax.set_title(ttl, fontsize=12)
        ax.coords[0].set_axislabel("Solar-X")
        ax.coords[1].set_axislabel("Solar-Y" if i == 0 else " ")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=unit)
    h = [Patch(facecolor=to_rgb(fc) + (min(a_ + 0.2, 1),), edgecolor=ec if ec else "none", label=c)
         for c, (_, fc, a_, ec) in CLASS_STYLE.items()]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=11)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 7. BCES fit (analytic covariance, Akritas & Bershady 1996)
# =============================================================================
REGIONS = ["umbra", "penumbra", "sunspot", "plage", "qs"]
NAMES   = {"umbra": "Umbra", "penumbra": "Penumbra", "sunspot": "Sunspot",
           "plage": "Plage", "qs": "Quiet Sun", "all": "Combined"}
COLORS  = {"umbra": "blue", "penumbra": "orange", "sunspot": "red",
           "plage": "magenta", "qs": "tab:green", "all": "0.4"}


def bces(x, y, sx_, sy_):
    n = x.size
    xm, ym = x.mean(), y.mean()
    dx, dy = x - xm, y - ym
    cxx = np.mean(dx**2) - np.mean(sx_**2)
    cyy = np.mean(dy**2) - np.mean(sy_**2)
    cxy = np.mean(dx * dy)
    b1, b2 = cxy / cxx, cyy / cxy
    s = np.sqrt((1 + b1**2) * (1 + b2**2))
    b3 = (b1 * b2 - 1 + s) / (b1 + b2)
    a1, a2, a3 = ym - b1 * xm, ym - b2 * xm, ym - b3 * xm
    xi1 = (dx * (y - b1 * x - a1) + b1 * sx_**2) / cxx
    xi2 = (dy * (y - b2 * x - a2) - sy_**2) / cxy
    xi3 = (b3 / ((b1 + b2) * s)) * ((1 + b2**2) * xi1 + (1 + b1**2) * xi2)
    out = {}
    for k, b, a_, xi in [("yx", b1, a1, xi1), ("xy", b2, a2, xi2), ("bis", b3, a3, xi3)]:
        z = y - b * x - xm * xi
        out[k] = dict(m=b, c=a_, cov=np.array(
            [[np.sum((xi - xi.mean())**2), np.sum((xi - xi.mean()) * (z - z.mean()))],
             [np.sum((xi - xi.mean()) * (z - z.mean())), np.sum((z - z.mean())**2)]]) / n**2)
    return out


def bces_scaled(x, y, sx_, sy_):
    """BCES on median-normalised data (numerical conditioning), back to original units."""
    x0, y0 = np.median(x), np.median(y)
    r = bces(x / x0, y / y0, sx_ / x0, sy_ / y0)
    k = y0 / x0
    J = np.diag([k, y0])
    for v in r.values():
        v["m"], v["c"], v["cov"] = v["m"] * k, v["c"] * y0, J @ v["cov"] @ J
    return r


def predict(xv, f):
    xv = np.asarray(xv, float)
    var = xv**2 * f["cov"][0, 0] + f["cov"][1, 1] + 2 * xv * f["cov"][0, 1]
    return f["m"] * xv + f["c"], np.sqrt(var)


def region_selections(label, good):
    sel = {"umbra": label == 3, "penumbra": label == 2, "sunspot": label >= 2,
           "plage": label == 1, "qs": label == 0}
    sel = {c: s & good for c, s in sel.items()}
    sel["all"] = good & (label >= 0)
    return sel


def run_fits(x_all, sx_all, y_all, sy_all, label):
    with np.errstate(invalid="ignore"):
        good = (np.isfinite(x_all) & np.isfinite(y_all) & np.isfinite(sx_all) & np.isfinite(sy_all)
                & (x_all > 0) & (y_all > 0) & (sx_all > 0) & (sy_all > 0))
    sel = region_selections(label, good)
    fit_res = {}
    for c in REGIONS + ["all"]:
        s = sel[c]
        x, y, sx_, sy_ = x_all[s], y_all[s], sx_all[s], sy_all[s]
        if x.size < MIN_N:
            print(f"{NAMES[c]:<10} skipped (n = {x.size})")
            continue
        r_p = np.corrcoef(x, y)[0, 1]
        if r_p <= 0:
            print(f"{NAMES[c]:<10} skipped (no positive correlation)")
            continue
        rb = bces_scaled(x, y, sx_, sy_)
        f = dict(n=x.size, r=r_p, x=x, y=y, sx=sx_, sy=sy_)
        f.update({k: rb[k] for k in ("yx", "xy", "bis")})
        b = f["bis"]
        rr = y - (b["m"] * x + b["c"])
        f["rmse"] = np.sqrt(np.mean(rr**2))
        f["sig_int"] = np.sqrt(max(np.var(rr, ddof=2) - np.mean(sy_**2 + b["m"]**2 * sx_**2), 0))
        fit_res[c] = f
    return fit_res, sel


def eqn(m, c):
    return f"y = {m:.4e}·x {'+' if c >= 0 else '-'} {abs(c):.4e}"


def nonneg(yv):
    yv = np.array(yv, float)
    yv[yv < 0] = np.nan
    return yv


def plot_region_scatter(path, x_all, y_all, sx_all, sy_all, sel, title, xlabel, ylabel):
    fig, axs = plt.subplots(1, 5, figsize=(26, 5.5))
    for ax, c in zip(axs[:4], ["qs", "plage", "penumbra", "umbra"]):
        s = sel[c]
        x, y = x_all[s], y_all[s]
        r = np.corrcoef(x, y)[0, 1] if x.size > 2 else np.nan
        ax.scatter(x, y, s=4, alpha=0.4, color=COLORS[c], rasterized=True)
        if x.size > 0:
            ax.errorbar(np.median(x), np.median(y), xerr=np.nanmedian(sx_all[s]),
                        yerr=np.nanmedian(sy_all[s]), fmt="o", color="k", ms=4, capsize=3,
                        label="median ± typical 1σ")
            ax.legend(loc="upper left", fontsize=9)
        ax.set_title(f"{NAMES[c]}   N = {s.sum()},  r = {r:.2f}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    ax = axs[4]
    for c in ["qs", "plage", "penumbra", "umbra"]:
        ax.scatter(x_all[sel[c]], y_all[sel[c]], s=3, alpha=0.3, color=COLORS[c],
                   label=f"{NAMES[c]} ({sel[c].sum()})", rasterized=True)
    ax.set_title("All regions")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(markerscale=4, fontsize=9)
    ax.grid(alpha=0.3)
    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fits(case_dir, fit_res, title, sfx, xlabel, ylabel):
    regions = [c for c in REGIONS if c in fit_res]
    for c in regions + (["all"] if "all" in fit_res else []):
        f = fit_res[c]
        b = f["bis"]
        fig, ax = plt.subplots(figsize=(6.8, 5.6))
        ax.scatter(f["x"], f["y"], s=3, alpha=0.45, color=COLORS[c], rasterized=True)
        xmax = f["x"].max() * 1.02
        xf = np.linspace(0, xmax, 200)
        yf, ef = predict(xf, b)
        ax.plot(xf, nonneg(yf), "k-", lw=2, zorder=5, label=f"BCES bisector: {eqn(b['m'], b['c'])}")
        ax.fill_between(xf, nonneg(yf - ef), nonneg(yf + ef), color="k", alpha=0.2,
                        label="bisector ±1σ")
        ax.set_xlim(left=-xmax * 0.02)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}: {NAMES[c]} (n = {f['n']})")
        sm, sc_ = np.sqrt(b["cov"][0, 0]), np.sqrt(b["cov"][1, 1])
        ax.text(0.97, 0.05,
                f"m   = {b['m']:.4e} ± {sm:.1e}\n"
                f"c   = {b['c']:.4e} ± {sc_:.1e}\n"
                f"ρmc = {b['cov'][0, 1] / (sm * sc_):+.2f}\n"
                f"r   = {f['r']:.3f}\n"
                f"1/m = {1 / b['m']:.4e} ± {sm / b['m']**2:.1e}",
                transform=ax.transAxes, ha="right", va="bottom", multialignment="left", fontsize=9,
                family="monospace", bbox=dict(fc="white", ec="gray", alpha=0.85))
        ax.legend(loc="upper left", fontsize=8)
        plt.tight_layout()
        fig.savefig(case_dir / f"final_fit_{NAMES[c].lower().replace(' ', '_')}_{sfx}.png", dpi=150)
        plt.close(fig)

    if regions:
        fig, ax = plt.subplots(figsize=(9, 6.8))
        for c in [r for r in regions if r != "sunspot"]:
            ax.scatter(fit_res[c]["x"], fit_res[c]["y"], s=3, alpha=0.3, color=COLORS[c],
                       rasterized=True, label=f"{NAMES[c]} (n = {fit_res[c]['n']})")
        xmax = max(fit_res[c]["x"].max() for c in regions) * 1.02
        xf = np.linspace(0, xmax, 200)
        for c in regions:
            b = fit_res[c]["bis"]
            ax.plot(xf, nonneg(b["m"] * xf + b["c"]), lw=1.6, ls="--", color=COLORS[c],
                    label=f"{NAMES[c]}: {eqn(b['m'], b['c'])}")
        if "all" in fit_res:
            b = fit_res["all"]["bis"]
            yf, ef = predict(xf, b)
            ax.plot(xf, nonneg(yf), "k-", lw=2.5, zorder=6, label=f"Combined: {eqn(b['m'], b['c'])}")
            ax.fill_between(xf, nonneg(yf - ef), nonneg(yf + ef), color="k", alpha=0.2, zorder=5)
        ax.set_xlim(left=-xmax * 0.02)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}: IRIS vs SUIT (BCES bisector)")
        ax.legend(fontsize=8, markerscale=3, loc="upper left", framealpha=0.9)
        plt.tight_layout()
        fig.savefig(case_dir / f"final_fit_all_regions_{sfx}.png", dpi=150)
        plt.close(fig)


def save_fit_tables(case_dir, fit_res, sfx, base_pdat):
    table = []
    for c in [r for r in REGIONS if r in fit_res] + (["all"] if "all" in fit_res else []):
        f = fit_res[c]
        b = f["bis"]
        sm, sc_ = np.sqrt(b["cov"][0, 0]), np.sqrt(b["cov"][1, 1])
        row = dict(region=NAMES[c], n=f["n"], r=f["r"], m_bis=b["m"], m_bis_err=sm,
                   c_bis=b["c"], c_bis_err=sc_, rho_mc=b["cov"][0, 1] / (sm * sc_),
                   m_yx=f["yx"]["m"], m_xy=f["xy"]["m"],
                   inv_m=1 / b["m"], inv_m_err=sm / b["m"]**2,
                   sig_int=f["sig_int"], rmse=f["rmse"])
        table.append(row)
        print(f"{row['region']:<11}{row['n']:>7d}{row['r']:>7.3f}"
              f"  m = {row['m_bis']:.4e} ± {sm:.1e}   c = {row['c_bis']:.4e} ± {sc_:.1e}"
              f"   σ_int = {row['sig_int']:.3e}")
    if table:
        with open(case_dir / f"calibration_{sfx}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
            w.writeheader()
            w.writerows(table)

    pdat = dict(base_pdat, regions=np.array(list(fit_res.keys())))
    for reg, f in fit_res.items():
        b = f["bis"]
        pdat[f"x_{reg}"], pdat[f"y_{reg}"] = f["x"].astype(np.float32), f["y"].astype(np.float32)
        pdat[f"sx_{reg}"], pdat[f"sy_{reg}"] = f["sx"].astype(np.float32), f["sy"].astype(np.float32)
        pdat[f"m_{reg}"], pdat[f"c_{reg}"], pdat[f"cov_{reg}"] = b["m"], b["c"], b["cov"]
        pdat[f"n_{reg}"], pdat[f"r_{reg}"] = f["n"], f["r"]
    np.savez_compressed(case_dir / f"paper_data_{sfx}.npz", **pdat)


# =============================================================================
# one case
# =============================================================================
def process_case(ar, filt):
    import sunpy.map
    from sunpy.time import parse_time

    t_start = time.time()
    TAG = f"NB0{filt}"
    suit_file, t_suit_name = suit_files_for(ar)[filt]
    iris_file, _, _ = match_iris(t_suit_name)
    case_dir = case_dir_for(ar, t_suit_name)
    case_dir.mkdir(parents=True, exist_ok=True)
    res = dict(ar=ar, date=f"{t_suit_name:%Y-%m-%d}", filter=TAG,
               suit_file=suit_file.name, iris_file=iris_file.name)
    print(f"===== AR {ar}  {TAG}  {t_suit_name}  |  IRIS {iris_file.name}")

    # ---- 2. IRIS ----
    eff_file, wav, eff_area, wav1, wav2 = load_eff_area(filt)
    like_path = build_iris_like(iris_file, eff_file, wav, eff_area, wav1, wav2, case_dir)
    iris_map, iris_err = load_iris_like(like_path, filt)

    # ---- SUIT + 3. error ----
    suit_map = sunpy.map.Map(str(suit_file))
    t_ref = parse_time(suit_map.date)
    res.update(suit_time=suit_map.date.isot, iris_time=iris_map.date.isot)
    print(f"SUIT time {suit_map.date.isot}   IRIS time {iris_map.date.isot}")
    rate_full, err_full, sinfo = suit_error(suit_map, filt)
    res.update(exptime_s=sinfo["exptime"], dark_e=sinfo["dark_e"],
               scatter_sigma_e=float(np.sqrt(sinfo["scatter_var_e"])))

    iris_map, dt_h, dTx, dTy = rotate_iris_to_suit(iris_map, suit_map)
    res.update(dt_iris_suit_h=float(dt_h), rot_dTx_arcsec=float(dTx.value),
               rot_dTy_arcsec=float(dTy.value))
    iris_err_map = sunpy.map.Map(iris_err, iris_map.meta)

    # ---- SDO ----
    sdo = find_sdo(sdo_dir_for(ar, t_suit_name))
    if sdo is None:
        raise FileNotFoundError(f"hmi / hmi_los / aia missing in {sdo_dir_for(ar, t_suit_name)}")
    maps = {k: sunpy.map.Map(str(p)) for k, p in zip(("hmi_ic", "hmi_los", "aia1600"), sdo)}
    for (k, mp), p in zip(maps.items(), sdo):
        dt = (parse_time(mp.date) - t_ref).to_value("sec")
        print(f"{k:8s} {Path(str(p)).name}  {mp.date.isot}  dt = {dt:+.0f} s")
        res[f"dt_{k}_s"] = float(dt)

    # ---- SUIT patch on the IRIS FOV ----
    bl, tr = iris_fov_box(iris_map, suit_map.coordinate_frame)
    grid = suit_grid(rate_full, err_full, bl, tr)
    del rate_full, err_full, suit_map
    gc.collect()
    print("SUIT median rel. error:", np.nanmedian(grid.err.data / grid.ref.data))

    # ---- 4. alignment (centroid) ----
    sy, sx = spot_px(grid.ref.data)
    print(f"\nSUIT spot centroid: x = {sx:.1f}, y = {sy:.1f} px")
    al, shifts = {}, {}
    for k, mp in (("hmi_ic", maps["hmi_ic"]), ("aia1600", maps["aia1600"]), ("iris", iris_map)):
        al[k], shifts[k] = align_to_suit(cutout(mp, grid, CUTOUT_PAD), k, grid, sx, sy)
    s = shifts["hmi_ic"]
    al["hmi_los"] = cutout(maps["hmi_los"], grid, CUTOUT_PAD).shift_reference_coord(
        s[0] * u.arcsec, s[1] * u.arcsec)
    s = shifts["iris"]
    iris_err_al = cutout(iris_err_map, grid, CUTOUT_PAD).shift_reference_coord(
        s[0] * u.arcsec, s[1] * u.arcsec)
    assert iris_err_al.data.shape == al["iris"].data.shape, "IRIS error and map grids differ"
    for k, v in shifts.items():
        res[f"shift_{k}_x"], res[f"shift_{k}_y"] = float(v[0]), float(v[1])
    del maps, iris_map, iris_err_map
    gc.collect()

    # ---- 5. degradation ----
    deg = {}
    for k in ("hmi_ic", "aia1600"):
        deg[k], _ = degrade_to_grid(al[k], grid)
    iris_big, iris_err_big = resample_with_error(al["iris"], iris_err_al.data, grid)
    iris_deg_big, iris_var_deg_big = norm_conv(iris_big, grid.kernel, var=iris_err_big**2)
    deg["iris"] = iris_deg_big[grid.ys, grid.xs]
    deg["iris_res"] = iris_big[grid.ys, grid.xs]
    iris_err = {"deg": np.sqrt(iris_var_deg_big[grid.ys, grid.xs]),
                "res": iris_err_big[grid.ys, grid.xs]}
    los_grid = al["hmi_los"].reproject_to(grid.ref.wcs, algorithm="interpolation",
                                          order="nearest-neighbor").data.astype(float)

    print("\nSpot residual after alignment (SUIT grid, degraded):")
    for k in ("hmi_ic", "aia1600", "iris"):
        cy_, cx_ = spot_px(deg[k], near=(sy, sx), box=30)
        print(f"  {k:8s} dx {sx - cx_:+.2f}, dy {sy - cy_:+.2f} px")

    # ---- 6. masks ----
    label, mstats = make_masks(deg["hmi_ic"], deg["aia1600"], los_grid, grid.ref.data)
    res.update(mstats)
    res.update({f"npx_{c}": int((label == k).sum()) for c, k in CLASS_CODE.items()})

    # ---- save maps ----
    nat = {k: al[k].submap(grid.bl, top_right=grid.tr) for k in ("hmi_ic", "hmi_los", "aia1600", "iris")}
    iris_err["sub"] = iris_err_al.submap(grid.bl, top_right=grid.tr).data
    save_all_maps(case_dir / "maps", TAG, grid, nat, deg, los_grid, label, iris_err)
    IU = "erg s$^{-1}$ cm$^{-2}$ sr$^{-1}$"
    plot_masks_on_suit_iris(
        case_dir / f"masks_on_suit_and_iris_{TAG}.png", grid,
        [(grid.ref.data, f"SUIT {TAG} (native)", "DN s$^{-1}$"),
         (deg["iris_res"], "IRIS SUIT-weighted (resampled only, SUIT grid)", IU),
         (deg["iris"], "IRIS SUIT-weighted (degraded, SUIT grid)", IU)],
        label, f"AR {ar}  {TAG}   (same masks in all panels)")

    # ---- 7. fits : degraded IRIS and resampled-only IRIS ----
    x_all = grid.ref.data.astype(float)                  # DN s-1
    sx_all = grid.err.data.astype(float)
    XLABEL = f"SUIT {TAG} [DN s$^{{-1}}$]"
    YLABEL = "IRIS [erg s$^{-1}$ cm$^{-2}$ sr$^{-1}$]"
    base_pdat = dict(ar=str(ar), tag=TAG, filt=filt, date=grid.ref.date.isot,
                     suit_time=res["suit_time"], iris_time=res["iris_time"],
                     t_exp=float(sinfo["exptime"]),
                     suit=x_all.astype(np.float32), suit_err=sx_all.astype(np.float32),
                     suit_header=grid.ref.fits_header.tostring(), label=label)

    for v, desc in FIT_VERSIONS.items():
        sfx = f"{TAG}_{v}"
        y_all = deg["iris"] if v == "ivdeg" else deg["iris_res"]
        sy_all = iris_err["deg"] if v == "ivdeg" else iris_err["res"]
        print(f"\n===== BCES fit: {desc} ({v})")
        fit_res, sel = run_fits(x_all, sx_all, y_all.astype(float), sy_all.astype(float), label)
        title = f"AR {ar} {TAG} ({v})"
        plot_region_scatter(case_dir / f"iris_vs_suit_by_region_{sfx}.png", x_all, y_all,
                            sx_all, sy_all, sel, f"{title}: {desc}", XLABEL, YLABEL)
        plot_fits(case_dir, fit_res, title, sfx, XLABEL, YLABEL)
        save_fit_tables(case_dir, fit_res, sfx,
                        dict(base_pdat, iris=y_all.astype(np.float32),
                             iris_err=sy_all.astype(np.float32), version=v))
        if "all" in fit_res:
            F = fit_res["all"]
            b = F["bis"]
            sm, sc_ = np.sqrt(b["cov"][0, 0]), np.sqrt(b["cov"][1, 1])
            print(f"CALIBRATION ({v}): I_IRIS = ({b['m']:.4e} ± {sm:.1e}) * SUIT[DN/s] "
                  f"{'+' if b['c'] >= 0 else '-'} ({abs(b['c']):.4e} ± {sc_:.1e})")
            res.update({f"n_all_{v}": int(F["n"]), f"r_all_{v}": float(F["r"]),
                        f"m_{v}": float(b["m"]), f"m_err_{v}": float(sm),
                        f"c_{v}": float(b["c"]), f"c_err_{v}": float(sc_),
                        f"sig_int_{v}": float(F["sig_int"])})

    res["status"] = "ok" if "m_ivdeg" in res or "m_ivnat" in res else "no combined fit"
    res["runtime_min"] = round((time.time() - t_start) / 60, 1)
    return res


# =============================================================================
# driver
# =============================================================================
SUMMARY_FIELDS = (["ar", "date", "filter", "status", "suit_time", "iris_time", "suit_file", "iris_file",
                   "dt_iris_suit_h", "rot_dTx_arcsec", "rot_dTy_arcsec",
                   "shift_iris_x", "shift_iris_y", "shift_hmi_ic_x", "shift_hmi_ic_y",
                   "shift_aia1600_x", "shift_aia1600_y",
                   "dt_hmi_ic_s", "dt_hmi_los_s", "dt_aia1600_s", "exptime_s",
                   "Ic_QS", "aia_I_QS", "aia_sig_QS", "n_qs_field",
                   "npx_qs", "npx_plage", "npx_penumbra", "npx_umbra"]
                  + [f"{k}_{v}" for v in FIT_VERSIONS
                     for k in ("n_all", "r_all", "m", "m_err", "c", "c_err", "sig_int")]
                  + ["runtime_min"])


def append_summary(row):
    FIG_ROOT.mkdir(parents=True, exist_ok=True)
    new = not SUMMARY.exists()
    with open(SUMMARY, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def worker(ar, filt):
    """Runs inside its own process; writes result_NB0X.json."""
    suit = suit_files_for(ar)
    case_dir = case_dir_for(ar, suit[filt][1])
    out = case_dir / f"result_NB0{filt}.json"
    try:
        res = process_case(ar, filt)
    except Exception as e:
        traceback.print_exc()
        res = dict(ar=ar, date=f"{suit[filt][1]:%Y-%m-%d}", filter=f"NB0{filt}",
                   suit_file=suit[filt][0].name, suit_time=suit[filt][1].isoformat(),
                   status=f"FAILED: {type(e).__name__}: {e}")
    finally:
        plt.close("all")
        gc.collect()
    out.write_text(json.dumps(res, indent=1, default=str))
    return 0 if res.get("status") == "ok" else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ar", nargs="+", help="one or more AR numbers")
    ap.add_argument("--filter", type=int, choices=[3, 4], help="only this filter")
    ap.add_argument("--redo", action="store_true", help="recompute cases already done")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        sys.exit(worker(args.ar[0], args.filter))

    ars = args.ar if args.ar else sorted(p.name for p in SUIT_ROOT.iterdir() if p.is_dir())
    filters = [args.filter] if args.filter else list(FILTERS)
    print(f"{len(ars)} AR folders, filters {filters}\n")

    for ar in ars:
        suit = suit_files_for(ar)
        for filt in filters:
            tag = f"NB0{filt}"
            if filt not in suit:
                print(f"{ar} {tag}: no SUIT file -> skip")
                append_summary(dict(ar=ar, filter=tag, status="no SUIT file"))
                continue
            suit_file, t_suit = suit[filt]
            row0 = dict(ar=ar, date=f"{t_suit:%Y-%m-%d}", filter=tag, suit_file=suit_file.name,
                        suit_time=t_suit.isoformat())
            m = match_iris(t_suit)
            if m is None:
                print(f"{ar} {tag} {t_suit:%Y-%m-%d}: no IRIS .fits on that day -> skip")
                append_summary(dict(row0, status="no IRIS same day"))
                continue
            row0.update(iris_file=m[0].name, iris_time=m[1].isoformat())

            if find_sdo(sdo_dir_for(ar, t_suit)) is None:
                print(f"{ar} {tag}: hmi / hmi_los / aia missing in {sdo_dir_for(ar, t_suit)} -> skip")
                append_summary(dict(row0, status="no HMI/LOS/AIA"))
                continue

            case_dir = case_dir_for(ar, t_suit)
            case_dir.mkdir(parents=True, exist_ok=True)
            res_file = case_dir / f"result_{tag}.json"
            if res_file.exists() and not args.redo:
                if json.loads(res_file.read_text()).get("status") == "ok":
                    print(f"{ar} {tag}: already done (use --redo) -> skip")
                    continue
            res_file.unlink(missing_ok=True)

            print(f"{ar} {tag} {t_suit}  IRIS {m[0].name} (|dt| {m[2] / 3600:.2f} h) ... ",
                  end="", flush=True)
            t0 = time.time()
            with open(case_dir / f"log_{tag}.txt", "w") as log:
                subprocess.run([sys.executable, os.path.abspath(__file__), "--worker",
                                "--ar", ar, "--filter", str(filt)],
                               stdout=log, stderr=subprocess.STDOUT)
            res = (json.loads(res_file.read_text()) if res_file.exists()
                   else dict(row0, status="CRASHED (see log)"))
            append_summary(res)
            print(f"{res.get('status')}  ({(time.time() - t0) / 60:.1f} min)")

    print(f"\nsummary: {SUMMARY}")


if __name__ == "__main__":
    main()