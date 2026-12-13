"""Reproduce the signed points in Juodzbalis et al., Nature 653, 1019 (2026).
Usage: python extract_fig2.py original.pdf --output points.csv
Requires PyMuPDF and NumPy. This targets the published vector layout only.
"""
import argparse
import csv
from pathlib import Path
import fitz
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("pdf", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
with fitz.open(args.pdf) as doc:
    page = next(p for p in doc if "Fig. 2 | One-dimensional rotation curve" in p.get_text())
    paths = page.get_drawings()

def bounds(index):
    return np.array(paths[index]["rect"], dtype=float)

# Fit all seven major ticks on each axis. PDF y increases downwards.
x = np.array([bounds(i)[0] for i in range(3,10)])
y = np.array([bounds(i)[1] for i in range(36,43)])
R = np.poly1d(np.polyfit(x, np.arange(-150,151,50), 1))
V = np.poly1d(np.polyfit(y, np.arange(-60,61,20), 1))
np.testing.assert_allclose(R(x), np.arange(-150,151,50), atol=.003)
np.testing.assert_allclose(V(y), np.arange(-60,61,20), atol=.003)
rows = []
for key, start, count, marker in [
    ("resolved_kinematics",67,4,90),
    ("spectroastrometry",75,2,94),
    ("spectroastrometry_fine",79,4,96),
]:
    for i in range(count):
        # Full path endpoints, including any part clipped by the axes.
        x0,cy,x1,cy2 = bounds(start+i)
        cx,y0,cx2,y1 = bounds(start+count+i)
        mx,my,mx1,my1 = bounds(marker+i)
        np.testing.assert_allclose([cx,cy,cx,cy], [cx2,cy2,(mx+mx1)/2,(my+my1)/2],atol=.004)
        values = [R(cx),R(cx)-R(x0),R(x1)-R(cx),V(cy),V(cy)-V(y1),V(y0)-V(cy)]
        if min(values[1:3]+values[4:]) <= 0:
            raise ValueError("Invalid error-bar geometry")
        rows.append([key,*[round(float(v),2) for v in values],"vector_digitized",
                     "Nature 653 p.1019 Fig.2; plotted coordinates and full bar lengths; doi:10.1038/s41586-026-10579-4"])
with args.output.open("w", newline="") as f:
    writer = csv.writer(f,lineterminator="\n")
    writer.writerow("component r_pc r_err_low_pc r_err_high_pc v_km_s v_err_low_km_s v_err_high_km_s source_kind source_note".split())
    writer.writerows(sorted(rows, key=lambda row: (["resolved_kinematics","spectroastrometry","spectroastrometry_fine"].index(row[0]),row[1])))
