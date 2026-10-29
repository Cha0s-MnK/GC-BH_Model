#!/usr/bin/env python3
"""
Plot compact z=0 TNG50/100/300-Dark M200c catalogs from dl4HMF.py.

Usage:  /home/software/miniconda3/envs/Cha0s/bin/python /home/czkong/GC-BH_Model/HMF/plot_dl_HMF.py
Author: Chuizheng Kong
Date:   2026-10-27

Use --data-dir for the catalog root. Other plotting options are forwarded
to the shared plot_TNG_HMF.py implementation.
"""

import argparse
from pathlib import Path
import subprocess
import sys

Parser = argparse.ArgumentParser(
    description="Plot minimal TNG50/100/300-Dark M200c HMF catalogs.",
    epilog="Options such as --mmin, --min-particles, and --output are forwarded to plot_TNG_HMF.py.",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
Parser.add_argument(
    "--data-dir", "--data_dir", dest="DataDir", default="/home/czkong/HMF",
    help="Absolute directory containing the compact dl4HMF.py catalogs.",
)
Args, PlotArgs = Parser.parse_known_args()
DataDir = Path(Args.DataDir).expanduser()
if not DataDir.is_absolute():
    Parser.error("--data-dir must be an absolute path.")
Command = [sys.executable, str(Path(__file__).with_name("plot_TNG_HMF.py"))]
for Suite in (50, 100, 300):
    Command.extend([
        f"--tng{Suite}",
        str(DataDir / f"TNG{Suite}-1-Dark/output/groups_099/fof_subhalo_tab_099.*.hdf5"),
    ])
Command.extend(["--output", str(DataDir / "tng50_tng100_tng300_hmf_z0")])
Command.extend(PlotArgs)
subprocess.run(Command, check=True)
