from reduce_pair import *
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from config import Omega_m0, Omega_Lambda0
from matplotlib.lines import Line2D

out = Path("../results")
out.mkdir(exist_ok=True)
V = json.load(open("../data/targets_z0_dark.json"))["full_box_selection"][
    "volume_physical_cmpc3"
]
m = pd.read_csv("../data/fixed_trees/id_lookup_large_dark.csv").set_index("halo_id_z0")
obs = pd.read_csv("data/lrd/obs.csv").query("type=='bol'")
grid = np.linspace(0, 11, 4001)
D = cumulative_trapezoid(
    (Omega_m0 * (1 + grid) ** 3 + Omega_Lambda0) ** -0.5, grid, initial=0
)
vol = (1 + Z) * np.interp(Z, grid, D) ** 2
modes = ["Nuclear only", "Nuclear light after off-centre growth", "All accreting BHs"]
colors = ["#2456a4", "#8b5da8", "#cf4b26"]
bins = [(4, 6), (6, 9), (4.5, 6.5), (6.5, 8.5), (5, 7), (7, 9)]
groups = [(0, 50), (50, 500), (500, 1500), (1500, 5568), (5568, 5807), (5807, 6180)]
summary = []
samples = []
cat = []
epochs = []
for k, (lo, hi) in enumerate(groups):
    pairs = []
    for j in range(4):
        base = Path(f"../r{k}{j}0")
        ext = Path(f"../r{k}{j}1")
        if k < 4 and j:
            continue
        if (k == 4 and j >= 2) or (k == 5 and j >= 1):
            base, ext = (Path(f"../z{k}{j}{v}") for v in [0, 1])
        if not all((f / "run_metadata.json").is_file() for f in (base, ext)):
            if "--partial" in sys.argv:
                continue
            raise FileNotFoundError(base)
        assert (base / "sms_birth.csv").read_bytes() == (
            ext / "sms_birth.csv"
        ).read_bytes()
        for f in [base, ext]:
            for p in f.glob("sms_halo*.gz"):
                cache = Path("../reduced/" + p.stem[8:] + "_" + f.name[-1] + ".npz")
                if not cache.exists() or cache.stat().st_mtime < p.stat().st_mtime:
                    process(p, int(f.name[-1]))
        pairs.append((base, ext))
    n = sum(len(pd.read_csv(b / "haloSummary.csv")) for b, e in pairs)
    nlong = sum(
        len(pd.read_csv(b / "haloSummary.csv"))
        for b, e in pairs
        if not b.name.startswith("z")
    )
    for pair in pairs:
        for off, f in enumerate(pair):
            meta = json.load(open(f / "run_metadata.json"))
            for key, value in dict(
                Eddington=1.0,
                N_S=2.2,
                p2=7.0,
                p3=0.5,
                accretion_duration_myr=20.0,
                disrupt="Jacobi",
                accretion_mode="episodic",
                ex_situ_mode="tide",
                f_h="time",
                fit="Rantala+2026",
                Mmin=1e5,
                IMBH=1.0,
                lg_cut_off_mass=7.0,
                r_h="evo",
                ts_m=0.2,
                ts_r=0.2,
                OffNuclearAccretion=bool(off),
            ).items():
                assert meta[key] == value, (f, key)
            x = pd.read_csv(f / "haloSummary.csv")
            x["off"] = off
            x["final_z"] = meta["final_redshift"]
            x["batch"] = f.name
            assert (x.M_SMS_cen == 0).all()
            y = pd.read_csv(f / "haloSummaryByZ.csv")
            y["off"] = off
            epochs.append(y)
            for r in x.itertuples():
                hid = r.hid_z0
                key = m.loc[hid, "simulation_key"]
                assert lo <= m.loc[hid, "file_index"] < hi
                w = (hi - lo) / n / V[key]
                wlong = (hi - lo) / nlong / V[key] if not f.name.startswith("z") else 0
                data = np.load(f"../reduced/{hid}_{off}.npz")
                assert data["error"] < 1e-7, (hid, float(data["error"]))
                summary.append(
                    [
                        hid,
                        key,
                        k,
                        off,
                        (hi - lo) / n,
                        w,
                        wlong,
                        *[float(data[a]) for a in ("early", "collapsed", "n", "error")],
                    ]
                )
                ix, nuc, outside, sms = data["a"]
                ix = ix.astype(int)
                for mode in [1, 2] if off else [0]:
                    logL = np.log10(
                        np.maximum(1.0, nuc + sms + (outside if mode == 2 else 0)) * L
                    )
                    for zl, zh in bins:
                        if zl < 7 and not wlong:
                            continue
                        weight = w if zl >= 7 else wlong
                        use = (Z >= zl) & (Z < zh)
                        wt = vol[ix] * use[ix] / vol[use].sum()
                        for center in range(42, 50):
                            density = (
                                weight
                                * wt[
                                    (logL >= center - 0.5) & (logL < center + 0.5)
                                ].sum()
                            )
                            samples.append(
                                [
                                    hid,
                                    key,
                                    k,
                                    mode,
                                    zl,
                                    zh,
                                    center,
                                    density,
                                    weight * wt[logL >= center].sum(),
                                ]
                            )
            cat.append(x)
s = pd.DataFrame(
    summary,
    columns="hid_z0 simulation stratum off N_over_n_z7 weight_z7 weight_long early collapsed sms_origin_sinks max_rel_error".split(),
)
s.merge(pd.concat(cat), on=["hid_z0", "off"]).to_csv(out / "paired.csv", index=False)
pd.concat(epochs).to_csv(out / "epochs.csv", index=False)
df = pd.DataFrame(
    samples, columns="halo simulation stratum mode zl zh logL phi n_ge".split()
)
df.to_csv(out / "contributions.csv", index=False)
keys = ["mode", "zl", "zh", "logL"]
res = df.groupby(keys)[["phi", "n_ge"]].sum().reset_index()
res.to_csv(out / "luminosity.csv", index=False)
obs.to_csv(out / "obs.csv", index=False)
print(
    s.groupby(["simulation", "off"]).agg(
        {"hid_z0": "size", "early": "sum", "collapsed": "sum", "max_rel_error": "max"}
    )
)
print(res.query("logL==45 and zl in [4,6]"))
fig, axes = plt.subplots(3, 2, figsize=(10, 10.2), sharex=True, sharey=True)
for ax, (zl, zh) in zip(axes.flat, bins):
    for mode in [0, 1, 2]:
        a = res.query("mode==@mode and zl==@zl and zh==@zh")
        ax.plot(
            a.logL,
            a.phi.where(a.phi > 0),
            color=colors[mode],
            lw=2,
            ls=["-", "--", "-"][mode],
            marker=["o", "s", "^"][mode],
            ms=4,
            label=modes[mode],
        )
    for r in obs.query("zl==@zl and zh==@zh").itertuples():
        up = r.limit == "upper"
        c = "#1e2734" if r.survey != "Greene24" else "#7c828d"
        ax.errorbar(
            r.x,
            r.phi,
            [
                [r.phi - r.low if np.isfinite(r.low) else 0],
                [r.high - r.phi if np.isfinite(r.high) else 0],
            ],
            fmt="v" if up else ("D" if r.survey == "Greene24" else "o"),
            mfc="white",
            color=c,
            capsize=2,
            ms=5,
        )
    ax.set(yscale="log", ylim=(1e-10, 1e-1), xlim=(41.75, 48.3), xticks=range(42, 49))
    ax.set_yticks([1e-2, 1e-4, 1e-6, 1e-8, 1e-10])
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["right", "top"]].set_visible(False)
    ax.text(
        0.03,
        1.04,
        f"{zl:g} ≤ z < {zh:g}",
        transform=ax.transAxes,
        weight="bold",
        fontsize=12,
    )
    ax.text(
        0.97,
        1.04,
        "Akins+24"
        if zl in [5, 7]
        else "Greene+25"
        if zl in [4, 6]
        else "Kokorev+24  /  Greene+24",
        ha="right",
        transform=ax.transAxes,
        fontsize=9,
    )
for ax in axes[:, 0]:
    ax.set_ylabel(r"$\Phi$  [cMpc$^{-3}$ dex$^{-1}$]")
for ax in axes[2]:
    ax.set_xlabel(r"$\log_{10}(L_{\rm bol}\,/\,{\rm erg\ s^{-1}})$")
fig.suptitle(
    "Accreting black holes and live collision products",
    x=0.08,
    ha="left",
    y=0.985,
    fontsize=16,
    weight="bold",
)
fig.legend(
    *axes.flat[0].get_legend_handles_labels(),
    loc="upper left",
    bbox_to_anchor=(0.07, 0.95),
    ncol=3,
    frameon=False,
)
fig.text(
    0.08,
    0.022,
    "Each model curve includes EMS/SMS light. Open symbols show LRD data. Downward triangles denote upper limits.\nOne source per branch, without colour or size cuts. Fixed 20 Myr windows at one Eddington rate.",
    fontsize=9,
)
fig.tight_layout(rect=[0, 0.06, 1, 0.91])
fig.savefig(out / "comparison.png", dpi=180)
