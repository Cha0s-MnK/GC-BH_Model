from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

mpl.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlelocation": "left",
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.6,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#e7e9eb",
        "grid.linewidth": 0.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    }
)
import argparse
from rotation_qso1 import RotationComparison

parser = argparse.ArgumentParser(
    description="Rebuild the three QSO1 figures from the tidal-release run."
)
parser.add_argument("--output", type=Path, default=Path("_plots_QSO1"))
args = parser.parse_args()
out = args.output
out.mkdir(exist_ok=True, parents=True)
data = Path(__file__).resolve().parents[1] / "data"
d = data / "lrd"
reference = d / "tide"
points = pd.read_csv(data / "Juodzbalis+2026Fig2/juodzbalis2026_fig2_points.csv")
rotation = pd.read_csv(reference / "rotation.csv")
halo = int(rotation.halo_id_z0.iloc[0])
profile = dict(
    r=rotation.r_pc.values,
    v=rotation.total.values[None, :],
    ref=rotation.reference.values,
    h=np.array([halo]),
)
for key in ["nfw", "sersic_stars", "central_bh", "deposited_stars"]:
    profile[key] = rotation[key].values[None, :]
RotationComparison(points=points, profile=profile, selected=halo, output=out)
(out / "QSO1_signed.pdf").replace(out / "Fig.01_RotationCurve.pdf")


def save(f, s):
    f.savefig(out / s, bbox_inches="tight", pad_inches=0.055)
    plt.close(f)


blue = "#205493"
red = "#b74720"
teal = "#00756b"
grey = "#586775"
black = "#202a32"
gold = "#ce8a23"
f, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.95), layout="constrained")
u = pd.read_csv(reference / "uv.csv")
a.plot(u.aperture_pc, u.iloc[:, 2], "-o", ms=3, color=teal, label="Deposited stars")
a.axhline(-15.60, color=red, ls="--", label="QSO1 (corrected)")
a.set(
    title="a   Nuclear UV light",
    xlabel="Aperture radius (pc)",
    ylabel=r"$M_{1450}$ (AB mag)",
    ylim=(max(-15.6, u.iloc[:, 2].max()) + 0.04, min(-15.6, u.iloc[:, 2].min()) - 0.04),
    xticks=[1, 2, 4, 6, 8, 10],
)
a.legend(loc="center left")
q = pd.read_csv(reference / "fractions.csv").query('sample=="selected"')
x = np.arange(4)
for z, col, offset in [(4.5, teal, -0.185), (6.5, blue, 0.185)]:
    y = (
        q[q.zlo == z]
        .set_index("band")
        .loc[["uv", "opt", "444", "bol"]]
        .luminosity_share.values
        * 100
    )
    bar = b.bar(x + offset, y, width=0.35, color=col, label=f"{z} < z < {z + 2}")
    b.bar_label(bar, fmt="%.0f", fontsize=7, padding=1)
b.set(
    title="b   Field stars in selected galaxies",
    ylabel="Share of weighted light (%)",
    xticks=x,
    xticklabels=["1450 Å", "5500 Å", "F444W", "Bol."],
    ylim=(0, 96),
)
b.legend(loc="upper right")
save(f, "Fig.02_UVmag.pdf")
obs = pd.read_csv(d / "obs.csv")
mod = pd.read_csv(reference / "model.csv")
f, axes = plt.subplots(2, 2, figsize=(7.15, 5.65), layout="constrained")
for ax, kind, typ, lo, hi, survey, title, xlabel, xrange in zip(
    axes.flat,
    ["Muv", "Muv", "Mopt", "intrinsic"],
    ["UV", "UV", "opt", "bol"],
    [4.5, 6.5, 4.5, 4.5],
    [6.5, 8.5, 4.9, 6.5],
    ["Kokorev24", "Kokorev24", "Ma25", "Kokorev24"],
    ["a   UV", "b   UV", "c   Optical", "d   Bolometric"],
    [r"$M_{1450}$ (AB mag)"] * 2
    + [r"$M_{5100}$ (AB mag)", r"$\log_{10}(L_{\rm bol} / {\rm erg\,s^{-1}})$"],
    [(-22.5, -16.5)] * 2 + [(-24.5, -17.5), (42.5, 47.5)],
):
    o = obs.query("survey==@survey and type==@typ and zl==@lo")
    t = o[o.limit.isna()]
    a = o[o.limit == "upper"]
    ax.errorbar(
        t.x,
        t.phi * 1e6,
        yerr=np.array([t.phi - t.low, t.high - t.phi]) * 1e6,
        fmt="o",
        color=black,
        ms=3.8,
        lw=1,
        capsize=2,
        label="Ma et al." if typ == "opt" else "Kokorev et al.",
        zorder=4,
    )
    ax.errorbar(
        a.x, a.phi * 1e6, yerr=a.phi * 6e5, uplims=True, fmt="_", color=black, lw=1
    )
    for j, c, ls, l in [
        ("Full", teal, "-", "Full"),
        ("YSC", red, "--", "Young clusters + EMS + BH"),
    ]:
        m = mod.query("type==@kind and zl==@lo and zh==@hi and model==@j").copy()
        m.loc[m.phi <= 0, "phi"] = np.nan
        ax.plot(
            m.x.where(m.x.between(*xrange)),
            m.phi * 1e6,
            ls,
            marker="s" if j == "Full" else "^",
            ms=3,
            color=c,
            label=l,
        )
        if j == "Full":
            ax.errorbar(m.x, m.phi * 1e6, yerr=m.se * 1e6, fmt="none", lw=0.9, color=c)
    ax.set(
        yscale="log",
        xlim=xrange,
        ylim=(0.005, 250),
        title=f"{title}   {lo} < z < {hi}",
        xlabel=xlabel,
        ylabel=r"$\Phi$ ($10^{-6}$ cMpc$^{-3}$ "
        + ("dex" if typ == "bol" else "mag")
        + r"$^{-1}$)",
    )
    ax.xaxis.set_major_locator(MultipleLocator(1))
    if typ == "UV" and lo == 4.5:
        ax.legend(loc="lower right", fontsize=7)
    if typ == "opt":
        ax.text(
            0.95,
            0.08,
            "Data: Ma et al.",
            transform=ax.transAxes,
            ha="right",
            fontsize=8,
        )
save(f, "Fig.03_LRD_LF.pdf")
