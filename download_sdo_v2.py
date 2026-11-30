#!/usr/bin/env python
"""
Download HMI continuum and AIA 1600 for every AR.
AIA is downloaded first using JSOC, followed by HMI using VSO.

Output:
    SDO_DIR/<AR>_<YYYY-MM-DD>/hmi/*.fits
    SDO_DIR/<AR>_<YYYY-MM-DD>/aia/*.fits

Usage:
  python download_sdo_v2.py
  python download_sdo_v2.py --ar 14046
  python download_sdo_v2.py --all

Requirements:
  pip install drms
"""

import argparse
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import astropy.units as u
import sunpy.map
from sunpy.time import parse_time
from sunpy.net import Fido, attrs as a

# ---------------- CONFIG ----------------
BASE = Path("/harsha/SUIT/SUIT_IRIS_CROSS_CALIB")
SUIT_ROOT = BASE / "data/suit_data/SUIT_DATA_2025"
IRIS_DIR = BASE / "data/iris_data"
SDO_DIR = BASE / "data/sdo"

N_TRY = 3
RETRY_DELAY = 30

# Replace with your registered JSOC email address
JSOC_EMAIL = "your_email@doman.name"

SUIT_RE = re.compile(
    r"_(\d{4}-\d{2}-\d{2})T(\d{2})\.(\d{2})\.(\d{2})\.\d+_[^_]*NB0(\d)\.fits$"
)
IRIS_RE = re.compile(
    r"^iris_l2_(\d{8})_(\d{6})_\d+_raster.*\.fits$"
)


def suit_files_for(ar):
    out = {}

    for f in sorted((SUIT_ROOT / ar).glob("SUT*.fits")):
        m = SUIT_RE.search(f.name)

        if m:
            t = datetime.strptime(
                f"{m[1]} {m[2]}:{m[3]}:{m[4]}",
                "%Y-%m-%d %H:%M:%S",
            )
            out.setdefault(int(m[5]), (f, t))

    return out


def iris_same_day(t_suit):
    for f in IRIS_DIR.glob("iris_l2_*.fits"):
        m = IRIS_RE.match(f.name)

        if (
            m
            and datetime.strptime(m[1], "%Y%m%d").date()
            == t_suit.date()
        ):
            return True

    return False


def fetch_with_retry(row, out_dir, method="VSO"):
    """Download a record with retries."""
    out_dir.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, N_TRY + 1):
        try:
            print(f"    {method} download attempt {attempt}/{N_TRY}")

            files = Fido.fetch(
                row,
                path=str(out_dir) + "/",
                progress=True,
                max_conn=1,
                timeout=600,
            )

            if len(files) > 0 and not files.errors:
                print("    Download successful:", files)
                return files[0]

            print(f"    Attempt {attempt}/{N_TRY} failed")

            if getattr(files, "errors", None):
                for error in files.errors:
                    print("    Download error:", error)

        except Exception as exc:
            print(f"    {type(exc).__name__}: {exc}")

        if attempt < N_TRY:
            print(f"    Waiting {RETRY_DELAY} seconds before retry...")
            time.sleep(RETRY_DELAY)

    return None


def download_aia_jsoc(t_ref, aia_dir):
    """Download the nearest AIA 1600 Å exposure from JSOC."""
    aia_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(aia_dir.glob("*.fits"))
    if existing:
        print("AIA FITS file already exists -> skip:", existing[0])
        return existing[0]

    print("\nSearching JSOC for AIA 1600...")

    try:
        aia_res = Fido.search(
            a.Time(
                t_ref - 1 * u.minute,
                t_ref + 1 * u.minute,
            ),
            a.jsoc.Series("aia.lev1_uv_24s"),
            a.Wavelength(1600 * u.angstrom),
            a.jsoc.Notify(JSOC_EMAIL),
        )

        aia_jsoc = aia_res["jsoc"]

        if len(aia_jsoc) == 0:
            print("No AIA records returned by JSOC.")
            return None

        t_rec = parse_time(aia_jsoc["T_REC"].astype(str))
        aia_dt = (t_rec - t_ref).to_value("sec")
        idx = int(np.argmin(np.abs(aia_dt)))

        print("Selected record:")
        print(aia_jsoc[idx])
        print("Time difference:", aia_dt[idx], "seconds")

        # Fetch only the selected record.
        files = Fido.fetch(
            aia_jsoc[idx:idx + 1],
            path=str(aia_dir) + "/",
            progress=True,
        )

        if len(files) > 0 and not files.errors:
            print("AIA download successful:", files[0])
            return files[0]

        print("AIA download failed:", files.errors)
        return None

    except Exception as exc:
        print(f"AIA JSOC error: {type(exc).__name__}: {exc}")
        return None


def download_hmi_vso(t_ref, hmi_dir):
    """Search VSO for HMI continuum and download the nearest exposure."""
    hmi_dir.mkdir(parents=True, exist_ok=True)

    existing = sorted(hmi_dir.glob("*.fits"))

    if existing:
        print("HMI FITS file already exists -> skip:", existing[0])
        return existing[0]

    print("\nSearching VSO for HMI continuum...")

    try:
        hmi_res = Fido.search(
            a.Time(
                t_ref - 0.5 * u.minute,
                t_ref + 0.5 * u.minute,
            ),
            a.Instrument.hmi,
            a.Physobs.intensity,
        )

        print(hmi_res)

        hmi_vso = hmi_res["vso"]

        if len(hmi_vso) == 0:
            print("No HMI records returned by VSO.")
            return None

        hmi_dt = (hmi_vso["Start Time"] - t_ref).to_value("sec")

        idx = int(np.argmin(np.abs(hmi_dt)))
        selected = hmi_vso[idx]

        print("Selected HMI record:")
        print(selected)
        print("Time difference:", hmi_dt[idx], "seconds")

        return fetch_with_retry(
            selected,
            hmi_dir,
            method="VSO HMI",
        )

    except Exception as exc:
        print(f"HMI search/download error: {type(exc).__name__}: {exc}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ar")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.ar:
        ars = [args.ar]
    else:
        ars = sorted(
            p.name for p in SUIT_ROOT.iterdir()
            if p.is_dir()
        )

    failed = []

    for ar in ars:
        suit = suit_files_for(ar)

        if not suit:
            print(f"{ar}: no SUIT file")
            continue

        suit_file, t_name = suit.get(3, next(iter(suit.values())))

        if not args.all and not iris_same_day(t_name):
            print(f"{ar} {t_name:%Y-%m-%d}: no IRIS that day -> skip")
            continue

        out_dir = SDO_DIR / f"{ar}_{t_name:%Y-%m-%d}"
        aia_dir = out_dir / "aia"
        hmi_dir = out_dir / "hmi"

        suit_map = sunpy.map.Map(str(suit_file))
        t_ref = parse_time(suit_map.date)

        print(f"\n===== AR {ar}   t_ref = {t_ref.isot}")

        # ---------------- AIA FIRST ----------------
        aia_file = download_aia_jsoc(t_ref, aia_dir)

        if aia_file is None:
            failed.append(f"{ar} AIA")

        # ---------------- HMI SECOND ----------------
        hmi_file = download_hmi_vso(t_ref, hmi_dir)

        if hmi_file is None:
            failed.append(f"{ar} HMI")

        del suit_map

    print("\nFailed downloads:", failed if failed else "none")

    if failed:
        print("Re-run the same command to retry missing files.")


if __name__ == "__main__":
    main()