"""Integrate the paired abundance and decompose changes in nuclear delivery."""

from reduce_pair import Z, L, Path, pd, np, json, gzip
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from config import Omega_m0, Omega_Lambda0

out = Path("../results")
s = pd.read_csv(out / "paired.csv")
grid = np.linspace(0, 11, 4001)
D = cumulative_trapezoid(
    (Omega_m0 * (1 + grid) ** 3 + Omega_Lambda0) ** -0.5, grid, initial=0
)
vol = (1 + Z) * np.interp(Z, grid, D) ** 2
rows = []
arrivals = []
for r in s.itertuples():
    h = r.hid_z0
    ix, nu, wand, sms = np.load(f"../reduced/{h}_{r.off}.npz")["a"]
    ix = ix.astype(int)
    for mode in [1, 2] if r.off else [0]:
        lum = (sms + nu + (wand if mode == 2 else 0)) * L
        for lo in np.arange(4.0, 9.0, 0.5):
            if lo < 7 and r.final_z > 4:
                continue
            use = (Z >= lo) & (Z < lo + 0.5)
            w = r.weight_long if lo < 7 else r.weight_z7
            wt = vol[ix] * use[ix] / vol[use].sum() * w
            for threshold in [44, 45, 46]:
                rows.append([h, mode, lo, threshold, wt[lum >= 10.0**threshold].sum()])
    d = json.load(gzip.open(f"../{r.batch}/sms_halo{h}.gz"))
    births = {}
    collapses = {}
    entries = {}
    early = {}
    for e in d["Events"]:
        i = e["GlobalIndex"]
        target = {
            "bh_birth": births,
            "collapse": collapses,
            "nuclear_incorporation": entries,
            "nuclear_arrival": early,
        }.get(e["Event"])
        if target is not None:
            assert i not in target
            target[i] = e
    for i, e in early.items():
        for events in [births, collapses, entries]:
            assert events[i]["TimeGyr"] == e["TimeGyr"]
            assert np.isclose(
                events[i]["ActualBHMassMsun"],
                e["CollisionProductBirthMsun"],
                rtol=1e-12,
            )
    sinks = [
        e
        for b in d["Branches"]
        for e in b["CentralHistory"]
        if e["event_type"] == "local_sink" and e["delta_M_SMBH_entry"] > 0
    ]
    assert len(sinks) == r.n_sunk, (h, len(sinks), r.n_sunk)
    assert np.isclose(
        sum(e["delta_M_SMBH_entry"] for e in sinks),
        pd.read_csv(f"../{r.batch}/python_evo_summary.csv")
        .query("hid_z0==@h and status<0")
        .M_IMBH_final.sum(),
    )
    arrivals.append(
        [
            h,
            r.off,
            r.final_z,
            len(sinks),
            sum(e["delta_M_SMBH_init"] for e in sinks),
            sum(e["delta_M_SMBH_entry"] for e in sinks),
            len(early),
            sum(e["ProductClass"] == "SMS" for e in early.values()),
            len(collapses),
            sum(e["ProductClass"] == "SMS" for e in collapses.values()),
        ]
    )
a = pd.DataFrame(
    arrivals,
    columns="hid_z0 off final_z sinks seed_mass entry_mass early early_SMS collapses SMS".split(),
)
a.to_csv(out / "delivery.csv", index=False)
print(a.groupby(["final_z", "off"]).sum())
q = pd.DataFrame(rows, columns="halo mode zl threshold density".split())
q.to_csv(out / "threshold_by_tree.csv", index=False)
q = q.groupby(["mode", "zl", "threshold"]).density.sum().reset_index()
q.to_csv(out / "threshold.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
for ax, threshold in zip(axs, [44, 45, 46]):
    for mode, c, marker, label in zip(
        range(3),
        ["#2456a4", "#8b5da8", "#cf4b26"],
        "os^",
        ["Nuclear only", "Nuclear light after off-centre growth", "All accreting BHs"],
    ):
        sub = q.query("mode==@mode and threshold==@threshold")
        ax.plot(
            sub.zl + 0.25,
            sub.density.where(sub.density > 0),
            color=c,
            marker=marker,
            ms=4,
            ls="--" if mode == 1 else "-",
            label=label,
        )
    ax.set(
        yscale="log",
        ylim=(1e-10, 2e-2),
        xlabel="Redshift",
        xticks=range(4, 10),
        xlim=(4, 9),
    )
    ax.set_title(r"$L_{\rm bol}\geq 10^{%d}\ {\rm erg\ s^{-1}}$" % threshold)
    ax.grid(axis="y", alpha=0.2)
    ax.axvline(7, color="#939aa2", lw=1, ls=":")
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel(r"Number density [cMpc$^{-3}$]")
fig.legend(
    *axs[0].get_legend_handles_labels(), loc="upper center", frameon=False, ncol=3
)
fig.text(
    0.065,
    0.03,
    "All curves include live EMS/SMS light. Blank bins have zero detections. The sample expands from 32 to 37 trees at z = 7.",
    fontsize=9,
)
fig.tight_layout(rect=[0, 0.07, 1, 0.92])
fig.savefig(out / "threshold.png", dpi=180)
