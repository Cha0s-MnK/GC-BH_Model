from pathlib import Path

root = Path(__file__).resolve().parents[1] / "data/lrd"
import numpy as np, pandas as pd

rows = []


def add(s, ref, kind, z, z2, x, y, lo, hi, limit=""):
    rows.append([s, ref, kind, z, z2, x, y, lo, hi, limit])


def dex(s, ref, kind, z, z2, data):
    for x, y, p, m in data:
        add(
            s,
            ref,
            kind,
            z,
            z2,
            x,
            10**y,
            10 ** (y - m) if m else None,
            10 ** (y + p) if p else None,
            "upper" if p == 0 else "",
        )


for r in pd.read_csv(root / "kokorev.csv").fillna({"limit": ""}).itertuples():
    add(
        "Kokorev24",
        "2401.09981v4 T2",
        r.type,
        r.zmin,
        r.zmax,
        r.x,
        10**r.logPhi,
        10 ** (r.logPhi - r.sig),
        10 ** (r.logPhi + r.sig),
        r.limit,
    )
for z, uv, bol in [
    (
        4.5,
        [(-19.5, 30, 6), (-19, 21, 7), (-18.5, 21, 8)],
        [(44, 10, 4), (45, 42, 7), (46, 10, 6)],
    ),
    (6.5, [(-19, 13, 5), (-18, 26, 7), (-17, 40, 10)], [(45, 26, 5), (46, 13, 5)]),
]:
    for kind, arr in [("UV", uv), ("bol", bol)]:
        for x, y, e in arr:
            add(
                "Greene24",
                "2309.05714 T" + ("4" if kind == "UV" else "5"),
                kind,
                z,
                z + 2,
                x,
                y * 1e-6,
                (y - e) * 1e-6,
                (y + e) * 1e-6,
            )
for z, arr in [
    (
        5,
        [
            (45, -3.99, 1.31, 0.81),
            (45.5, -4.39, 0.65, 0.34),
            (46, -4.54, 0.31, 0.18),
            (46.5, -4.80, 0.22, 0.14),
            (47, -5.32, 0.19, 0.16),
        ],
    ),
    (
        7,
        [
            (45.5, -4.19, 1.30, 0.59),
            (46, -4.42, 0.58, 0.28),
            (46.5, -4.67, 0.26, 0.17),
            (47, -5.32, 0.29, 0.35),
        ],
    ),
]:
    dex("Akins24", "2406.10341 T3 full", "bol", z, z + 2, arr)
# Vector coordinates on PDF page 9. The lowest error bars are clipped.
for z, z2, y0, dy, pts in [
    (
        4,
        6,
        154.850,
        31.872,
        [
            (43, 154.026, 144.364, None),
            (44, 127.091, 122.403, 134.233),
            (45, 138.819, 132.365, 151.299),
        ],
    ),
    (
        6,
        9,
        154.234,
        32.130,
        [(43, 155.136, 144.823, None), (44, 130.134, 125.072, 138.159)],
    ),
]:

    def phi(y):
        return 10 ** (-5 + (y0 - y) / dy) if y else None

    for x, y, top, bot in pts:
        add(
            "Greene25",
            "2509.05434 F3 digitized",
            "bol",
            z,
            z2,
            x,
            phi(y),
            phi(bot),
            phi(top),
        )
dex(
    "Ma25",
    "2509.02662 T2",
    "opt",
    4.5,
    4.9,
    [
        (-25, -7.53, 0, 0),
        (-24, -7.57, 0.52, 0.76),
        (-23, -5.85, 0.30, 0.76),
        (-22, -5.01, 0.15, 0.24),
        (-21, -4.49, 0.14, 0.11),
        (-20, -4.31, 0.20, 0.19),
        (-19, -4.72, 0.19, 0.23),
    ],
)
for name, pts in [
    (
        "phot",
        [
            (-20, -5.65, 0.16, 0.21),
            (-21, -5.84, 0.09, 0.10),
            (-22, -6.27, 0.07, 0.07),
            (-23, -7.55, 0.22, 0.30),
            (-24, -7.88, 0.30, 3.21),
        ],
    ),
    (
        "spec",
        [
            (-20, -6.16, 0.21, 0.21),
            (-21, -6.31, 0.11, 0.12),
            (-22, -6.75, 0.10, 0.11),
            (-23, -8.27, 0.33, 0.57),
        ],
    ),
]:
    dex("Ma26 " + name, "2611.26685 T2", "opt", 2.1, 2.55, pts)
for x, y, e in [(-22.5, 6.04, 0), (-20.9, 3.53, 2.50), (-19.6, 7.81, 5.54)]:
    add(
        "Kapoor26",
        "2607.00084v2 T2 LRD",
        "opt",
        1.9,
        2.5,
        x,
        y * 1e-6,
        (y - e) * 1e-6,
        (y + e) * 1e-6,
        "upper" if not e else "",
    )
for x, y, p, m in [
    (6.25, 17.7, 0, 0),
    (6.75, 19.1, 9.6, 12.5),
    (7.25, 17.1, 7.1, 5.9),
    (7.75, 6.36, 3.19, 3.58),
    (8.25, 0.84, 1.25, 0.73),
]:
    add(
        "Taylor26",
        "2610.37564 T2",
        "BH",
        7,
        9.5,
        x,
        y * 1e-6,
        (y - m) * 1e-6,
        (y + p) * 1e-6,
        "upper" if not p else "",
    )
for s, ref, src in [
    ("NEXUS", "2606.09721 T4", "nexus"),
    ("Ma26", "2611.26685 S5.2", "ma2026"),
]:
    for a in pd.read_csv(root / (src + ".csv")).itertuples():
        y = a.n_per_million
        add(
            s + " " + getattr(a, "sample", ""),
            ref,
            "n",
            a.zlo,
            a.zhi,
            (a.zlo + a.zhi) / 2,
            y * 1e-6,
            (y - a.minus) * 1e-6,
            (y + a.plus) * 1e-6,
        )
q = pd.DataFrame(rows, columns="survey source type zl zh x phi low high limit".split())
q.survey = q.survey.str.strip()
assert (q.phi > 0).all() and not ((q.low > q.phi) | (q.high < q.phi)).any()
q.to_csv(root / "obs.csv", index=False)
print(q.groupby("survey").size(), len(q))
