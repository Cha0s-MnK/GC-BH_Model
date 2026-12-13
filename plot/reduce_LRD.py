import pandas as pd, numpy as np
from astropy.cosmology import FlatLambdaCDM
import sys
import argparse, shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
parser = argparse.ArgumentParser(
    description="Rebin stage-2 events at the original Eddington ratio of 2"
)
parser.add_argument("--events", type=Path, default=root / "data/lrd/events")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
D = args.events
outdir = args.output
outdir.mkdir(exist_ok=True, parents=True)
if outdir.resolve() in [D.resolve(), (root / "data/lrd/reference").resolve()]:
    raise ValueError("Choose a separate output directory")
import config as c

C = FlatLambdaCDM(c.H0, c.Omega_m0)


def V(z):
    return C.comoving_distance(z).value ** 3


W = pd.read_csv(D / "weights.csv").set_index("halo_id_z0")
out = []


def save(label, kind, z, hi, x, width, data):
    v = data.reindex(W.index, fill_value=0)
    var = 0
    for _, g in W.groupby("bin"):
        n = len(g)
        N = g.w.sum()
        var += N * N * (1 - n / N) * (v[g.index] / g.w).var() / n
    out.append(
        [
            label,
            kind,
            z,
            hi,
            x,
            width,
            data.sum() / width,
            np.sqrt(var) / width,
            data[data != 0].index.map(lambda i: i if i >= 0 else -i - 1).nunique(),
        ]
    )


a = pd.read_csv(D / "opt.csv.gz")
orig = pd.read_csv(D / "events.csv.gz").query("zlo>=4.5")
np.testing.assert_allclose(a.weight, orig.weight)
assert (a.selected.to_numpy() == orig.selected.to_numpy()).all()


def mag(x):
    return 31.4 - 2.5 * np.log10(x * 1e32 / (4 * np.pi * (10 * c.pc * 100) ** 2))


for label, flag, stars in [
    ("Full", "selected", ["field", "gc"]),
    ("YSC", "youngSel", ["young"]),
]:
    b = a[a[flag]].copy()
    for k in ["uv", "opt", "bol"]:
        b[k] = sum(b[k + s] for s in stars + ["ems", "bh"])
    b["Muv"] = mag(b.uv)
    b["Mopt"] = mag(b.opt)
    b["intrinsic"] = np.log10(b.bol)
    b["proxy"] = np.log10(5 * b.opt * 2.99792458e18 / 5100)
    b["nuclear"] = np.log10(np.maximum(b.bolbh, 1))
    for zl, zh in [(4.5, 6.5), (6.5, 8.5), (4.5, 4.9), (4.5, 6), (6, 8.5)]:
        d = b[(b.z >= zl) & (b.z < zh)].copy()
        d["w"] = (
            d.weight
            * np.where(d.zlo == 4.5, V(6.5) - V(4.5), V(8.5) - V(6.5))
            / (V(zh) - V(zl))
            * 1e-6
        )
        d["h"] = np.where(d.run == "rare", -d.h - 1, d.h)
        if zh - zl == 2:
            bright = d[(d.Muv >= -21.5) & (d.Muv < -18.5)]
            save(
                label, "brightUV", zl, zh, (zl + zh) / 2, 1, bright.groupby("h").w.sum()
            )
        for k, centers in [
            ("Muv", range(-24, -11)),
            ("Mopt", range(-26, -13)),
            ("intrinsic", range(40, 49)),
            ("proxy", range(40, 49)),
            ("nuclear", range(40, 49)),
        ]:
            for x in centers:
                m = d[(d[k] >= x - 0.5) & (d[k] < x + 0.5)]
                save(label, k, zl, zh, x, 1, m.groupby("h").w.sum())
        if zh - zl == 2:
            for x in np.arange(-23, -14, 0.5):
                m = d[(d.Muv >= x - 0.25) & (d.Muv < x + 0.25)]
                save(label, "MuvHalf", zl, zh, x, 0.5, m.groupby("h").w.sum())
            save(label, "selected", zl, zh, (zl + zh) / 2, 1, d.groupby("h").w.sum())
            print(
                label,
                zl,
                "n",
                d.w.sum() * 1e6,
                "max logbol",
                d.intrinsic.max(),
                "brightest",
                d.Muv.min(),
                "mean L5100 to true",
                np.average(10 ** (d.proxy - d.intrinsic), weights=d.w),
            )
t = pd.read_csv(D / "contributions.csv")
for (k, z, lo), b in t.groupby(["series", "zlo", "lower"]):
    if k not in ["Taylor", "Akins", "Greene", "LF", "all", "L44", "L45"]:
        continue
    width = 0.5 if k in ["Taylor", "Akins"] else 1
    x = lo + width / 2 - (np.log10(2 * 1.26e38) if k == "Taylor" else 0)
    hi = z + (
        2.5
        if k == "Taylor"
        else 3
        if k == "Greene" and z == 6
        else 2
        if k in ["Akins", "Greene", "LF"]
        else 1
    )
    if k in ["all", "L44", "L45"]:
        if z == 1.99:
            hi = 2.5
        x = (z + hi) / 2
    save(
        "MPB",
        k,
        z,
        hi,
        round(x, 5),
        width,
        b.assign(y=b.weight * b.density).groupby("h").y.sum(),
    )
m = pd.DataFrame(out, columns="model type zl zh x width phi se hosts".split())
m.to_csv(outdir / "model.csv", index=False)
import pandas as pd, numpy as np

df = pd.read_csv(D / "events.csv.gz")
s = []
ct = []
parts = []
for z, d in df.groupby("zlo"):
    l = d.bolems + d.bolbh
    print(z, len(d), d.weight[d.selected].sum(), d.weight[d.bright].sum())
    for variant in ["gc", "young", "new", "exotic"]:
        b = d[variant + "Bright"]
        u = d[variant + "Sel"]
        ct.append(
            [
                z,
                variant,
                *[
                    d.weight[i].sum()
                    for i in [
                        d.bright,
                        b,
                        d.selected,
                        u,
                        u & d.selected,
                        d.selected & ~u,
                        u & ~d.selected,
                    ]
                ],
                d.loc[u, "h"].nunique(),
            ]
        )
    for label, mask in [
        ("selected", d.selected),
        ("bright", d.bright),
        ("active", l > 0),
        ("L44", l >= 1e44),
        ("selectedL44", d.selected & (l >= 1e44)),
        ("both", d.selected & (d.bolbh > 0) & (d.bolems > 0)),
        ("selectedBH", d.selected & (d.bolbh > 0)),
        ("youngSel", d.youngSel),
    ]:
        a = d[mask]
        if a.empty:
            continue
        w = a.weight.values

        def quant(f):
            ix = np.argsort(f)
            return f[ix][
                np.searchsorted(np.cumsum(w[ix]), np.array([0.16, 0.5, 0.84]) * w.sum())
            ]

        for band in ["bol", "uv", "opt", "Ks" if z == 2.1 else "444"]:
            F, G, Y, N, E, B = [
                a[band + k].values for k in ["field", "gc", "young", "new", "ems", "bh"]
            ]
            T = F + G + E + B
            f = F / T
            s.append(
                [
                    z,
                    label,
                    band,
                    w.sum(),
                    a.h.nunique(),
                    *quant(f),
                    np.average(f, weights=w),
                    np.average(f, weights=T * w),
                    np.average(f < 0.1, weights=w),
                    np.average(f > 0.5, weights=w),
                    *[(w * x).sum() / (w * T).sum() for x in [G, Y, N, E, B]],
                    np.average((Y + E + B) / T, weights=w),
                    np.average((N + E + B) / T, weights=w),
                ]
            )
            if label == "selected":
                for h, p in a.assign(wL=w * T, wF=w * F).groupby("h"):
                    parts.append([z, band, h, p.weight.sum(), p.wF.sum(), p.wL.sum()])
m = pd.DataFrame(
    s,
    columns="zlo sample band n hosts p16 median p84 mean luminosity_share below10 above50 gc_share young_share new_share ems_share bh_share young_kept_mean new_kept_mean".split(),
)
m.to_csv(outdir / "fractions.csv", index=False)
pd.DataFrame(parts, columns="zlo band h n field_lum total_lum".split()).to_csv(
    outdir / "hosts.csv", index=False
)
c = pd.DataFrame(
    ct,
    columns="zlo variant bright_full bright_reduced selected_full selected_reduced retained lost gained hosts_reduced".split(),
)
c.to_csv(outdir / "counts.csv", index=False)
print(c.round(4).to_string(index=False))
print(
    m.query('sample=="selected" or sample=="L44" or sample=="bright" and zlo==2.1')
    .round(4)
    .to_string(index=False)
)

q = pd.read_csv(D / "funnel_hosts.csv")
q.groupby(["zl", "sample"])[["F444", "red", "colour", "compact"]].sum().to_csv(
    outdir / "funnel.csv"
)
shutil.copyfile(D / "rare.csv", outdir / "rare.csv")
x = df
rows = []
for z in [4.5, 6.5]:
    u = x[(x.zlo == z) & x.selected]
    for i, b in enumerate(["bol", "uv", "opt", "444"]):
        F, G, Y, E, B = [u[b + k].values for k in ["field", "gc", "young", "ems", "bh"]]
        T = F + G + E + B
        w = u.weight.values

        def quant(v):
            order = np.argsort(v)
            return np.interp([0.16, 0.5, 0.84], w[order].cumsum() / w.sum(), v[order])

        lost = (F + G - Y) / T
        cut = (Y + E + B) / T
        rows.append(
            [
                z,
                b,
                *quant(lost),
                *quant(-2.5 * np.log10(np.maximum(cut, 1.0e-100))),
                np.average(cut, weights=T * w),
            ]
        )
a = pd.DataFrame(
    rows,
    columns="zlo band loss16 loss50 loss84 dmag16 dmag50 dmag84 integrated_kept".split(),
)
a.to_csv(outdir / "young.csv", index=False)
print(a.round(3).to_string(index=False))
