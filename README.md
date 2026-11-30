# SUIT – IRIS cross-calibration

Three scripts, run in this order:

| Step | Script | What it does |
|---|---|---|
| 1 | `download_hmi_los.py` | Downloads the HMI LOS magnetogram matching the HMI continuum of each case |
| 2 | `run_cross_calib_v6.py` | Masks, degradation, SUIT error, BCES fits, maps, tables |
| 3 | `make_paper_figure_v2.py` | Paper figure (fit + SUIT + IRIS with masks) from the step 2 output |

Requires: `numpy`, `scipy`, `matplotlib`, `astropy`, `sunpy`, `reproject`, `drms`, `irispy-lmsal`.

## Data layout

```
/harsha/SUIT/SUIT_IRIS_CROSS_CALIB/
├── data/
│   ├── suit_data/SUIT_DATA_2025/<AR>/SUT_*NB03.fits, SUT_*NB04.fits
│   ├── iris_data/iris_l2_*_raster*.fits
│   └── sdo/<AR>_<YYYY-MM-DD>/
│       ├── hmi/       one HMI continuum file
│       ├── hmi_los/   one HMI LOS file   (step 1)
│       └── aia/       one AIA 1600 file
└── figures/           output of steps 2 and 3
```

Effective-area files: `/harsha/SUIT/nb3/harsha/IRIS_Data/NB3_*.txt`, `NB4_*.txt`.

---

## 1. `download_hmi_los.py`

**Modify once:** `JSOC_EMAIL` (must be registered at JSOC). Paths are at the top (`BASE`, `SDO_DIR`).

```bash
python download_hmi_los.py                       # all <AR>_<date> folders
python download_hmi_los.py --ar 14046            # one AR
python download_hmi_los.py --ar 14046 14076      # several ARs
python download_hmi_los.py --redo                # download again
```

Picks `hmi.M_45s` or `hmi.M_720s` to match the continuum cadence and prints the LOS − continuum time difference (warning if > 60 s).

---

## 2. `run_cross_calib_v6.py`

```bash
python run_cross_calib_v6.py                          # all ARs, NB03 + NB04
python run_cross_calib_v6.py --ar 14046 14076         # some ARs, both filters
python run_cross_calib_v6.py --ar 14046 --filter 4    # one case
python run_cross_calib_v6.py --redo                   # recompute finished cases
```

Each case runs in its own process; its log is `figures/<AR>_<date>/log_NB0X.txt`.

### What to modify (CONFIG block at the top)

| Setting | Meaning | Current |
|---|---|---|
| `BASE`, `SUIT_ROOT`, `IRIS_DIR`, `EFF_DIR`, `SDO_DIR`, `FIG_ROOT` | paths | as above |
| `QUADRANT_OF_CHANNEL` | which image quadrant is gain channel E/F/G/H | E=bl, F=br, G=tr, H=tl (to confirm) |
| `READ_NOISE_E` | read noise σ in e⁻ | √9 = 3 |
| `DARK_RATE`, `READ_TIME` | dark D = DARK_RATE × EXPTIME + READ_TIME | 1.82, 18 (as in the PDF) |
| `SCATTER_PCT` | scatter residual in % per filter; `None` = off-disk box method (PDF Eq. 4) | `None` |
| `PRNU_PCT` | PRNU residual in % per filter | 0 (value still needed) |
| `PSF_FWHM_PX` | SUIT PSF FWHM in SUIT pixels | 8 (5.6″) |
| `BLOS_QS` | quiet Sun if \|B_LOS\| < this [G] | 20 |
| `UMBRA_MAX`, `PENUMBRA_MAX` | thresholds × ⟨I_QS⟩ in degraded HMI continuum | 0.6, 0.9 |
| `K_PLAGE` | plage if AIA > ⟨I_QS⟩ + K σ_QS | 1.0 |
| `MIN_N` | minimum pixels per region for a fit | 20 |

### Output, per case in `figures/<AR>_<date>/`

- `maps/` — FITS + PNG of every map before and after degradation (HMI continuum, HMI LOS, AIA 1600, IRIS, SUIT in DN s⁻¹ with error, `labels_NB0X.fits`), with mask contours
- `masks_on_suit_and_iris_NB0X.png` — SUIT | IRIS resampled | IRIS degraded, same masks
- Two fits, suffix `_ivdeg` (IRIS degraded) and `_ivnat` (IRIS resampled only):
  `final_fit_*_NB0X_<v>.png`, `iris_vs_suit_by_region_NB0X_<v>.png`, `calibration_NB0X_<v>.csv`, `paper_data_NB0X_<v>.npz`
- `result_NB0X.json`

Global: `figures/calibration_summary.csv` (one row per case, including SUIT and IRIS times).

---

## 3. `make_paper_figure_v2.py`

```bash
python make_paper_figure_v2.py figures/14046_2025-04-03/paper_data_NB03_ivdeg.npz
python make_paper_figure_v2.py figures/*/paper_data_NB0*_ivdeg.npz      # all cases
```

Output next to the npz: `paper_fig_<AR>_NB0X.pdf` and `.png`.

### What to modify (STYLE block at the top)

| Setting | Meaning |
|---|---|
| `FONT`, `FIGSIZE`, `WIDTH_RATIOS` | text size, figure size, fit : SUIT : IRIS panel widths |
| `X_TICK_SPACING`, `Y_TICK_SPACING` | arcsec between map ticks |
| `IRIS_SCALE`, `SUIT_SCALE` | axis / colorbar scale factors |
| `LEGEND_NCOL`, `off_set` | fit legend columns, legend font = FONT − off_set |
| `SHOW_CLASS_FILL_QS` | light fill for quiet Sun on the maps |
| `SUIT_PER_SEC` | **set to `False` for v6 files** (see below) |

### Using it with v6 output

- v6 already stores SUIT in DN s⁻¹. With `SUIT_PER_SEC = True` the map is divided by the exposure time a second time. **Set `SUIT_PER_SEC = False`.**
- The output name does not include `ivdeg` / `ivnat`, so running both files for the same case overwrites the figure. Run one version at a time, or add the version to the output name.
