from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import argparse

root = Path(__file__).resolve().parents[1] / "data/lrd"
parser = argparse.ArgumentParser(
    description="Plot the stage-2 LRD comparison from summary tables"
)
parser.add_argument("--input-dir", type=Path, default=root / "reference")
parser.add_argument("--plot-dir", type=Path, default=Path("_plots_LRD"))
parser.add_argument("--obs", type=Path, default=root / "obs.csv")
args = parser.parse_args()
D = args.input_dir
out = args.plot_dir
out.mkdir(exist_ok=True, parents=True)
print("Stage-2 comparison from tables in", D.resolve())
obs = pd.read_csv(args.obs).fillna({"limit": ""})
mod = pd.read_csv(D / "model.csv")
rare = pd.read_csv(D / "rare.csv")
teal = "#007970"
blue = "#3455a1"
red = "#c04320"
purple = "#854688"
gold = "#ae6900"
grey = "#526275"
mpl.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
        "axes.labelcolor": "#172d40",
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "legend.fontsize": 8.7,
    }
)
pdf = PdfPages(out / "LRD-observations.pdf")
seen = set()


def page(title, sub):
    global fig, ax
    fig, ax = plt.subplots(1, 2, figsize=(11.8, 5.9))
    fig.subplots_adjust(left=0.088, right=0.969, bottom=0.206, top=0.763, wspace=0.255)
    fig.text(0.045, 0.917, title, fontsize=17, weight="bold", color="#132d43")
    fig.text(0.045, 0.858, sub, fontsize=10.3, color=grey)
    for a in ax:
        a.grid(axis="y", color="#e2e8ea", lw=0.7)
        a.set_axisbelow(True)


def end(note):
    for a in ax:
        a.legend(frameon=False, loc="lower left", handlelength=2.35, labelspacing=0.37)
    fig.text(0.045, 0.045, note, fontsize=9, color=grey)
    pdf.savefig(fig)
    plt.close(fig)


def dat(a, s, k, z, c, marker, name=None):
    t = obs[(obs.survey == s) & (obs.type == k) & (obs.zl == z)]
    assert len(t), (s, k, z)
    seen.update(t.index)
    for i, r in enumerate(t.itertuples()):
        y = np.log10(r.phi)
        err = [
            [y - np.log10(r.low) if r.low > 0 else 0],
            [np.log10(r.high) - y if r.high > 0 else 0],
        ]
        a.errorbar(
            r.x,
            y,
            yerr=0.25 if r.limit else err,
            fmt=marker,
            color=c,
            mfc="white",
            mew=1.3,
            ms=5.8,
            capsize=2,
            lw=1.0,
            uplims=r.limit == "upper",
            lolims=r.limit == "lower",
            label=(name or s) if not i else None,
            zorder=5,
        )


def model(a, k, z, zh, which, c, ls, label):
    t = mod[
        (mod.type == k) & (mod.zl == z) & (mod.zh == zh) & (mod.model == which)
    ].sort_values("x")
    assert len(t), (k, z, zh)
    v = t.phi.where(t.phi > 0)
    a.plot(t.x, np.log10(v), ls, marker="o", ms=3.7, color=c, lw=1.75, label=label)
    if c == teal:
        a.fill_between(
            t.x,
            np.log10((v - t.se).where(v > t.se)),
            np.log10(v + t.se),
            color=c,
            alpha=0.12,
            lw=0,
        )


def pair(a, k, z, zh):
    model(a, k, z, zh, "Full", teal, "-", "All components")
    model(a, k, z, zh, "YSC", blue, "--", "YSC + EMS + BH")


mag = r"$\log_{10}\,\Phi$  [cMpc$^{-3}$ mag$^{-1}$]"
dex = r"$\log_{10}\,\Phi$  [cMpc$^{-3}$ dex$^{-1}$]"
lum = r"$\log_{10}(L_{\rm bol}\,/\,{\rm erg\,s^{-1}})$"
page(
    "01   Rest-frame ultraviolet luminosity function",
    "Both model samples pass the same colour, F444W and compactness cuts. The reduced model retains clusters younger than 10 Myr.",
)
for a, z in zip(ax, [4.5, 6.5]):
    pair(a, "Muv", z, z + 2)
    dat(a, "Kokorev24", "UV", z, red, "o", "Kokorev et al. 2024")
    dat(a, "Greene24", "UV", z, purple, "s", "Greene et al. 2024")
    a.set(
        title=f"{z} < z < {z + 2}",
        xlim=(-22.5, -13.7),
        ylim=(-8.15, -3.55),
        xlabel=r"$M_{1450}$  [AB mag]",
        ylabel=mag,
    )
end(
    "Observed bins are 1 mag (Kokorev) and 0.5 mag (Greene). Teal shading shows sampling error only. Empty model bins are omitted."
)
page(
    "02   Optical continuum and the bright end",
    "The high-redshift model uses a 100 Å rest-frame window centred on 5100 Å. The lower-redshift panel shows observations only.",
)
a, b = ax
pair(a, "Mopt", 4.5, 4.9)
dat(a, "Ma25", "opt", 4.5, red, "s", "Ma et al. 2025, Table 2")
a.set(
    title="4.5 < z < 4.9",
    xlabel=r"$M_{5100}$  [AB mag]",
    ylabel=mag,
    xlim=(-25.6, -17.4),
    ylim=(-9.55, -3.55),
)
dat(b, "Ma26 phot", "opt", 2.1, red, "o", "Ma et al. 2026, photometric")
dat(b, "Ma26 spec", "opt", 2.1, purple, "s", "Ma et al. 2026, calibrated")
dat(b, "Kapoor26", "opt", 1.9, gold, "^", "Kapoor et al. 2026, EIGER")
b.set(
    title="1.9–2.5 and 2.10–2.55",
    xlabel="Reported optical absolute magnitude [AB]",
    ylabel=mag,
    xlim=(-24.65, -19),
    ylim=(-11.35, -4.4),
)
b.text(
    0.04,
    0.89,
    "No baseline candidates at 2.10 < z < 2.55",
    transform=b.transAxes,
    fontsize=9,
    color=teal,
)
end(
    "Ma 2026 uses 5500 Å in the text and 5100 Å in Table 2. EIGER uses 5100 Å. Values are shown as published, with no colour conversion."
)
page(
    "03   Bolometric luminosity functions by emission component",
    "Teal and blue include stellar light from selected candidates. Grey counts all active main-progenitor nuclei, without a colour cut.",
)
for a, z in zip(ax, [4.5, 6.5]):
    pair(a, "intrinsic", z, z + 2)
    model(a, "LF", z, z + 2, "MPB", grey, ":", "Active BHs only")
    dat(a, "Kokorev24", "bol", z, red, "o", "Kokorev et al. 2024")
    dat(a, "Greene24", "bol", z, purple, "s", "Greene et al. 2024")
    a.set(
        title=f"{z} < z < {z + 2}",
        xlabel=lum,
        ylabel=dex,
        xlim=(40.55, 47.55),
        ylim=(-8.95, -3.25),
    )
end(
    "Published luminosities are inferred from SED fits or emission lines. The model uses intrinsic power. AGN and galaxy luminosities have different definitions."
)
page(
    "04   Sensitivity to the bolometric correction",
    "The 5100 Å estimate applies a factor of five to the entire selected continuum. This tests the estimator on the model SED.",
)
for a, z, zh, z1, z2 in zip(ax, [4, 6], [6, 9], [4.5, 6], [6, 8.5]):
    model(a, "intrinsic", z1, z2, "Full", teal, "-", "Intrinsic galaxy luminosity")
    model(a, "proxy", z1, z2, "Full", blue, "--", r"$5\,\lambda L_\lambda(5100\,\AA)$")
    model(a, "Greene", z, zh, "MPB", grey, ":", "Active BHs only")
    dat(a, "Greene25", "bol", z, red, "o", "Greene et al. 2025, Fig. 3")
    a.set(
        title=f"Observed {z}–{zh}   /   selected model {z1}–{z2}",
        xlabel=lum,
        ylabel=dex,
        xlim=(40.6, 46),
        ylim=(-8.5, -3.25),
    )
end(
    "The active BH curve uses the full observed redshift interval. Purple data in the original figure were digitized. Lower errors at log L = 43 are clipped there."
)
page(
    "05   Bright AGN in COSMOS-Web",
    "Akins et al. infer high intrinsic AGN luminosities from reddened SEDs. Points show their full sample. Model curves use 0.5 dex bins.",
)
for a, z in zip(ax, [5, 7]):
    model(a, "Akins", z, z + 2, "MPB", teal, "-", "Active main-progenitor BHs")
    dat(a, "Akins24", "bol", z, red, "s", "Akins et al. 2024, Table 3")
    a.set(
        title=f"{z} < z < {z + 2}",
        xlabel=lum,
        ylabel=dex,
        xlim=(40.7, 47.5),
        ylim=(-8.4, -2.3),
    )
end(
    "The simulation samples 63 descendants. A lack of massive hosts limits the bright tail. The survey and simulation volumes differ substantially."
)
page(
    "06   Number density and active black hole masses",
    "Activity, colour and broad-line cuts select different populations. Only the high-redshift mass panel includes a separate rare-branch calculation.",
)
a, b = ax
for k, c, ls, label in [
    ("all", grey, "-", "All active nuclei"),
    ("L44", blue, "--", r"$L_{\rm BH}\geq10^{44}$ erg/s"),
    ("L45", purple, ":", r"$L_{\rm BH}\geq10^{45}$ erg/s"),
]:
    t = mod[mod.type == k]
    a.stairs(
        np.log10(t.phi.where(t.phi > 0)),
        np.r_[t.zl, t.zh.iloc[-1]],
        baseline=None,
        color=c,
        ls=ls,
        lw=1.7,
        label=label,
    )
for i, r in enumerate(mod.query('type=="selected" and model=="Full"').itertuples()):
    a.errorbar(
        r.x,
        np.log10(r.phi),
        xerr=1,
        fmt="D",
        ms=5,
        c=teal,
        label="LRD colour selection" if not i else None,
    )
for s, z, c, m, l in [
    ("NEXUS", 2.3, red, "o", "NEXUS broad Hα"),
    ("Ma26 photometric", 2.1, gold, "s", "Ma 2026 phot."),
    ("Ma26 calibrated", 2.1, "#763752", "^", "Ma 2026 calibrated"),
]:
    for i, lo in enumerate(obs[obs.survey == s].zl):
        dat(a, s, "n", lo, c, m, l if i == 0 else "_nolegend_")
a.set(
    title="Redshift evolution",
    xlabel="Redshift",
    ylabel=r"$\log_{10}\,n$  [cMpc$^{-3}$]",
    xlim=(1.65, 10.6),
    ylim=(-9.65, -3),
)
model(b, "Taylor", 7, 9.5, "MPB", teal, "-", "Active nuclei, 7–9.5")
b.plot(6.25, np.log10(rare.phi.sum()), "*", ms=11, c=blue, label="Rare MPBs, 7–9.5")
dat(b, "Taylor26", "BH", 7, red, "s", "Taylor et al. 2026, 7–9.5")
dat(b, "Kokorev24", "BH", 4.5, purple, "o", "Kokorev 2024, 4.5–6.5")
b.set(
    title="Active BH mass function",
    xlabel=r"$\log_{10}(M_{\rm BH}/M_\odot)$",
    ylabel=dex,
    xlim=(3, 8.9),
    ylim=(-9.45, -3.15),
)
end(
    "Kokorev masses assume Eddington-limited emission. Taylor masses use broad Hβ. The blue star replaces the empty sampled bin. Arrows mark limits."
)
page(
    "07   Which criterion removes luminous galaxies?",
    "Weighted abundances after cumulative cuts. The UV panel uses the three detected bright bins in both Kokorev redshift intervals.",
)
q = pd.read_csv(D / "funnel.csv")
for a, key, title in zip(
    ax,
    ["UV", "bol"],
    [r"$-21.5 \leq M_{1450} < -18.5$", r"$L_{\rm galaxy} \geq 10^{44.5}$ erg/s"],
):
    for z, clr in [(4.5, teal), (6.5, blue)]:
        u = q.query("zl==@z and sample==@key").iloc[0]
        v = u[["F444", "red", "colour", "compact"]].to_numpy(float)
        a.plot(range(4), np.log10(v), "-o", c=clr, label=f"{z} < z < {z + 2}")
        for i, y in enumerate(v):
            a.annotate(
                f"{y:.3g}",
                (i, np.log10(y)),
                xytext=(0, 9 if z == 4.5 else -15),
                textcoords="offset points",
                ha="center",
                color=clr,
            )
    a.set(
        title=title,
        xticks=range(4),
        xticklabels=["F444W", "Red colours", "All colours", "Compact"],
        ylim=(-1.86, 3.65),
        xlim=(-0.28, 3.28),
        ylabel=r"$\log_{10}(n / 10^{-6}\,\mathrm{cMpc}^{-3})$",
    )
end(
    "Numbers beside points are linear densities per million comoving Mpc³. Compactness uses the F444W aperture ratio. No photometric noise is applied."
)
pdf.close()
assert len(seen) == len(obs)

q = pd.read_csv(D / "fractions.csv").query('sample=="selected"')
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.25), layout="constrained", sharey=True)
for ax, z in zip(axes, [4.5, 6.5]):
    a = q[q.zlo == z].set_index("band").loc[["bol", "uv", "opt", "444"]]
    left = np.zeros(4)
    for col, label, color in [
        ("luminosity_share", "Field", "#0a797c"),
        ("gc_share", "All cluster-born stars", "#88c7b8"),
        ("ems_share", "EMS", "#eeac4d"),
        ("bh_share", "Nuclear BH", "#404875"),
    ]:
        v = a[col].values * 100
        ax.barh(range(4), v, left=left, color=color, label=label, height=0.62)
        for i, val in enumerate(v):
            if val > 9:
                ax.text(
                    left[i] + val / 2,
                    i,
                    f"{val:.1f}%",
                    va="center",
                    ha="center",
                    fontsize=9,
                    color="white"
                    if col in ["luminosity_share", "bh_share"]
                    else "#192633",
                )
        left += v
    np.testing.assert_allclose(left, 100)
    ax.set(
        xlim=(0, 100),
        yticks=range(4),
        yticklabels=["Bolometric", "1450 Å", "5500 Å", "F444W"],
        title=f"{z} < z < {z + 2}",
        xlabel="Share of weighted signal (%)",
    )
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].invert_yaxis()
fig.legend(
    *axes[0].get_legend_handles_labels(),
    loc="outside lower center",
    ncol=4,
    frameon=False,
)
fig.suptitle("LRD candidates selected with all components", weight="bold")
fig.savefig(out / "Field-stars.pdf")
plt.close(fig)
