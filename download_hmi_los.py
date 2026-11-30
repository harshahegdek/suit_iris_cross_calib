#!/usr/bin/env python
"""
Download the HMI line-of-sight magnetogram that matches the HMI continuum
already present in SDO_DIR/<AR>_<date>/hmi/ and save it in SDO_DIR/<AR>_<date>/hmi_los/.

  * time  : taken from the continuum file (closest LOS record to it)
  * series: hmi.M_45s if the continuum is 45 s cadence, hmi.M_720s if 720 s

Usage:
  python download_hmi_los.py               # all AR folders
  python download_hmi_los.py --ar 14046    # one AR
  python download_hmi_los.py --ar 14046 14076 14092   # several ARs
  python download_hmi_los.py --redo        # download again even if present
"""
import argparse
from pathlib import Path

import astropy.units as u
from astropy.time import Time
import sunpy.map
from sunpy.net import Fido, attrs as a

# =============================================================================
# CONFIG
# =============================================================================
BASE       = Path("/harsha/SUIT/SUIT_IRIS_CROSS_CALIB")
SDO_DIR    = BASE / "data/sdo"                  # <AR>_<date>/hmi/ (continuum), <AR>_<date>/hmi_los/ (output)
JSOC_EMAIL = "your_email@*.com"  # must be registered at JSOC
MAX_DT     = 60 * u.s                           # warn if LOS - continuum time exceeds this


# =============================================================================
# helpers
# =============================================================================
def continuum_file(ar_dir):
    """The single continuum FITS in <AR>/hmi/, or None."""
    files = sorted((ar_dir / "hmi").glob("*.fits"))
    if not files:
        return None
    if len(files) > 1:
        print(f"  WARNING: {len(files)} files in {ar_dir / 'hmi'}, using {files[0].name}")
    return files[0]


def continuum_time_and_series(cont_file):
    """Observation time of the continuum and the matching LOS series name."""
    m = sunpy.map.Map(str(cont_file))
    cadence = float(m.meta.get("cadence", 45.0))
    series = "hmi.M_720s" if abs(cadence - 720) < 1 else "hmi.M_45s"
    return Time(m.date), series, cadence


def trec_to_time(trec):
    """JSOC T_REC string '2025.04.01_13:19:30_TAI' -> astropy Time."""
    s = str(trec).replace("_TAI", "").replace("_", " ").replace(".", "-", 2)
    return Time(s, scale="tai")


def search_los(t, series, cadence):
    """JSOC search around t; returns the result table row index closest in time."""
    half = cadence * u.s
    res = Fido.search(a.Time(t - half, t + half),
                      a.jsoc.Series(series),
                      a.jsoc.Notify(JSOC_EMAIL))
    if len(res) == 0 or len(res[0]) == 0:
        return None, None
    dts = [abs((trec_to_time(tr) - t).to(u.s)) for tr in res[0]["T_REC"]]
    i = min(range(len(dts)), key=lambda k: dts[k])
    return res, i


def download_los(ar_dir, redo=False):
    los_dir = ar_dir / "hmi_los"
    if not redo and list(los_dir.glob("*.fits")):
        print(f"{ar_dir.name}: LOS already present -> skip (use --redo)")
        return

    cont = continuum_file(ar_dir)
    if cont is None:
        print(f"{ar_dir.name}: no continuum in hmi/ -> skip")
        return

    t, series, cadence = continuum_time_and_series(cont)
    print(f"{ar_dir.name}: continuum {cont.name}  t = {t.isot}  -> {series}")

    res, i = search_los(t, series, cadence)
    if res is None:
        print(f"{ar_dir.name}: no {series} record found near {t.isot}")
        return

    los_dir.mkdir(parents=True, exist_ok=True)
    for old in los_dir.glob("*.fits"):          # only reached with --redo
        old.unlink()
    files = Fido.fetch(res[0, i], path=str(los_dir / "{file}"))
    if not files:
        print(f"{ar_dir.name}: download failed ({files.errors})")
        return

    los = sunpy.map.Map(files[0])
    dt = (Time(los.date) - t).to(u.s)
    flag = "  <-- WARNING: large time difference" if abs(dt) > MAX_DT else ""
    print(f"  saved {Path(files[0]).name}  LOS - continuum = {dt:+.1f}{flag}")


# =============================================================================
# driver
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ar", nargs="+", help="one or more AR numbers, e.g. --ar 14046 14076")
    ap.add_argument("--redo", action="store_true", help="download again even if present")
    args = ap.parse_args()

    # folders are <AR>_<YYYY-MM-DD>, same as sdo_dir_for() in run_cross_calib_v5.py
    patterns = [f"{ar}_*" for ar in args.ar] if args.ar else ["*_*"]
    ars = []
    for pattern in patterns:
        found = sorted(p for p in SDO_DIR.glob(pattern) if p.is_dir())
        if not found:
            print(f"no folder matching {SDO_DIR / pattern}")
        ars += found
    for ar_dir in ars:
        try:
            download_los(ar_dir, redo=args.redo)
        except Exception as e:
            print(f"{ar_dir.name}: FAILED {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
