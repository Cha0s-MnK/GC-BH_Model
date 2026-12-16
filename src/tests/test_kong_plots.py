"""Check the paper CLI and reduction against the archived stage-2 tables."""
from pathlib import Path
import subprocess
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "plot" / "plot_Kong+2027b.py"


def test_reference(tmp_path):
    subprocess.run([sys.executable, SCRIPT, "--plot-dir", tmp_path],
                   check=True, cwd=tmp_path)
    for name in ["Fig.01_RotationCurve", "Fig.02_UVmag", "Fig.03_LRD_LF",
                 "Field-stars", "LRD-observations"]:
        assert (tmp_path / f"{name}.pdf").read_bytes().startswith(b"%PDF-")
    data = ROOT / "data/lrd"
    for name in ["model", "rare", "funnel", "counts", "fractions", "young", "obs"]:
        expected = data if name == "obs" else data / "reference"
        actual = tmp_path if name == "obs" else tmp_path / "tables"
        pd.testing.assert_frame_equal(
            pd.read_csv(actual / f"{name}.csv"),
            pd.read_csv(expected / f"{name}.csv"),
            check_dtype=False, rtol=1e-7, atol=1e-13,
        )


def test_four_paper_entry_points():
    for name in ["plot_Choksi+2018.py", "plot_Gao+2024.py",
                 "plot_Kong&Li2026a.py", "plot_Kong+2027b.py"]:
        subprocess.run([sys.executable, ROOT / "plot" / name, "--help"],
                       check=True, capture_output=True)
