from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt
from scipy.integrate import quad
import argparse

parser = argparse.ArgumentParser(
    description="Check projected NFW speeds by numerical mass integration"
)
parser.add_argument("--plot-dir", type=Path, required=True)
parser.add_argument("--halo", type=int)
args = parser.parse_args()
D = args.plot_dir
p = np.load(D / "allprofiles.npz")
r = p["r"]
u = pd.read_csv(D / "background.csv").set_index("halo_id_z0").loc[p["h"]]


def I(x):
    return quad(lambda t: t / (1 + t) ** 2, 0, x, epsabs=1.0e-21, epsrel=1.0e-11)[0]


mass = np.array(
    [
        [
            row.halo_mass_msun * I(x * 0.001 * row.c_vir / row.r_v_kpc) / I(row.c_vir)
            for x in r
        ]
        for row in u.itertuples()
    ]
)
dm = np.sin(np.deg2rad(52)) * np.sqrt(4.300931494278067e-3 * mass / r)
no_dm = np.sqrt(
    p["deposited_stars"] ** 2 + p["sersic_stars"] ** 2 + p["central_bh"] ** 2
)
v = p["v"]
np.testing.assert_allclose(dm, p["nfw"], rtol=1e-10)
np.testing.assert_allclose(v**2, no_dm**2 + dm**2, rtol=1e-10)
q = (
    pd.read_csv(D / "scores.csv")
    .set_index("halo_id_z0")
    .loc[p["h"], ["M_UV", "rotation_score"]]
    .copy()
)
q["noDM"] = np.sqrt(((no_dm - p["ref"]) ** 2).mean(axis=1))
for k, y in [("withDM10", v), ("noDM10", no_dm)]:
    q[k] = np.sqrt(((y - p["ref"])[:, r >= 10] ** 2).mean(axis=1))
q.to_csv(D / "dm_ranks.csv")
for k in q.columns[1:]:
    print(k, q.query("M_UV>-16.98")[k].nsmallest(2).to_dict())
print("max relative error in vDM", np.max(abs(dm / p["nfw"] - 1)), "samples", v.size)
halo = (
    args.halo
    if args.halo is not None
    else q.query("M_UV>-16.98").rotation_score.idxmin()
)
i = list(p["h"]).index(halo)
a = pd.DataFrame(
    dict(
        r_pc=r,
        withDM=v[i],
        withoutDM=no_dm[i],
        vDM=dm[i],
        DMmass=mass[i],
        DMfraction=(dm[i] / v[i]) ** 2,
    )
)
a.to_csv(D / f"dm{halo}.csv", index=False)
t = pd.DataFrame(dict(r_pc=[1, 10, 12, 48, 100, 160]))
for col in a.columns[1:]:
    t[col] = np.interp(t.r_pc, r, a[col])
print(t.round(4).to_string(index=False))
fig, (ax, b) = plt.subplots(
    2, 1, sharex=True, figsize=(7.2, 5.5), layout="constrained", height_ratios=[2.3, 1]
)
ax.plot(r, v[i], c="#ae391e", lw=2.2, label="Total including NFW")
ax.plot(r, no_dm[i], "--", c="#1b5378", lw=2, label="Stars + central BH")
ax.plot(r, dm[i], ":", c="#097a64", lw=2, label="NFW alone")
ax.set(
    xlim=(10, 160),
    ylim=(0, max(105, 1.1 * v[i, r >= 10].max())),
    ylabel="Projected speed [km/s]",
    title=f"Halo {halo}   /   Dark matter contribution at z ≈ 7",
)
ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper right")
b.plot(r, 100 * a.DMfraction, c="#097a64", lw=2)
b.set(
    xlabel="Radius [pc]",
    ylabel="DM share of $v^2$ [%]",
    ylim=(0, max(30, 110 * a.DMfraction.max())),
    xticks=[10, 30, 50, 70, 90, 110, 130, 150, 160],
)
for ax in [ax, b]:
    ax.grid(alpha=0.2)
    ax.spines[["right", "top"]].set_visible(False)
fig.savefig(D / "Fig.08_DM.pdf")
